# phase1_ingestion.py


from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import yt_dlp
import re
import os
import json

load_dotenv()

def get_video_ids_from_channel(channel_url: str) -> list[str]:
    ydl_opts = {
        'quiet': True,
        'extract_flat': True,
        'playlistend': 10,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(channel_url, download=False)
        entries = info.get('entries', [])
        video_ids = [entry['id'] for entry in entries if entry.get('id')]

    print(f"Found {len(video_ids)} videos.")
    return video_ids


def get_transcript(video_id: str) -> str | None:
    """
    Uses yt-dlp to fetch transcript reliably.
    """
    ydl_opts = {
        'quiet': True,
        'skip_download': True,
        'writeautomaticsub': True,
        'subtitlesformat': 'json3',
        'subtitleslangs': ['en'],
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(
                f"https://youtube.com/watch?v={video_id}",
                download=False
            )

            subtitles = info.get('subtitles', {}) or info.get('automatic_captions', {})

            if 'en' not in subtitles:
                print(f"  ⚠️  No English transcript for {video_id}")
                return None

            en_subs = subtitles['en']

            sub_data = None
            for fmt in en_subs:
                if fmt.get('ext') == 'json3':
                    sub_data = fmt
                    break

            if not sub_data:
                sub_data = en_subs[0]

            import urllib.request, json
            with urllib.request.urlopen(sub_data['url']) as response:
                content = json.loads(response.read().decode())

            texts = []
            for event in content.get('events', []):
                for seg in event.get('segs', []):
                    t = seg.get('utf8', '').strip()
                    if t and t != '\n':
                        texts.append(t)

            full_text = ' '.join(texts)
            return clean_text(full_text)

    except Exception as e:
        print(f"  ⚠️  No transcript for {video_id}: {e}")
        return None


def clean_text(text: str) -> str:
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def chunk_transcript(text: str, video_id: str, title: str) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_text(text)
    return [
        {
            "text": chunk,
            "metadata": {
                "video_id": video_id,
                "title": title,
                "chunk_index": i,
                "source": f"https://youtube.com/watch?v={video_id}"
            }
        }
        for i, chunk in enumerate(chunks)
    ]


def get_video_title(video_id: str) -> str:
    ydl_opts = {'quiet': True}
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(
                f"https://youtube.com/watch?v={video_id}",
                download=False
            )
            return info.get('title', video_id)
    except:
        return video_id


def ingest_channel(channel_url: str) -> list[dict]:
    video_ids = get_video_ids_from_channel(channel_url)
    all_chunks = []

    for video_id in video_ids:
        print(f"\nProcessing: {video_id}")
        title = get_video_title(video_id)
        transcript = get_transcript(video_id)
        if transcript:
            chunks = chunk_transcript(transcript, video_id, title)
            all_chunks.extend(chunks)
            print(f"  ✅ {len(chunks)} chunks from '{title}'")

    print(f"\nTotal chunks ready for embedding: {len(all_chunks)}")
    return all_chunks


if __name__ == "__main__":
    CHANNEL_URL = "https://www.youtube.com/@AndrejKarpathy"

    chunks = ingest_channel(CHANNEL_URL)

    if chunks:
        with open("data/chunks.json", "w") as f:
            json.dump(chunks, f)

        print(f"\n💾 Saved {len(chunks)} chunks to data/chunks.json")
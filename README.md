# 🎬 YouTube Channel RAG

An intelligent Q&A system built over Andrej Karpathy's YouTube channel using
Retrieval-Augmented Generation (RAG).

## 🚀 Demo
> Ask anything about GPT, backpropagation, tokenizers, and neural networks
> — answers are grounded in actual video transcripts with source citations.

## 🏗️ Architecture
```
YouTube Channel
      ↓
Transcript Ingestion (yt-dlp)
      ↓
Chunking (RecursiveCharacterTextSplitter)
      ↓
Embeddings (sentence-transformers/all-MiniLM-L6-v2)
      ↓
Vector Store (ChromaDB)
      ↓
Retrieval + Generation (Llama 3.3 70B via Groq)
      ↓
Gradio UI
```

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Transcript Fetching | yt-dlp |
| Chunking | LangChain RecursiveCharacterTextSplitter |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector Database | ChromaDB |
| LLM | Llama 3.3 70B (Groq API) |
| UI | Gradio |

## ⚙️ Setup

1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/youtube-rag.git
cd youtube-rag
```

2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

3. Install dependencies
```bash
pip install -r requirements.txt
```

4. Add your API key to `.env`
```
GROQ_API_KEY=your_key_here
```

5. Run ingestion (once)
```bash
python phase1_ingestion.py
python phase2_embeddings.py
```

6. Launch the app
```bash
python app.py
```

## 📁 Project Structure
```
youtube-rag/
├── phase1_ingestion.py    # Transcript fetching + chunking
├── phase2_embeddings.py   # Embedding + ChromaDB storage
├── phase3_retriever.py    # Retrieval logic
├── phase4_rag_chain.py    # RAG chain
├── app.py                 # Gradio UI
└── data/                  # Chunks + vector DB (gitignored)
```
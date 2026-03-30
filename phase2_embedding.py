# phase2_embeddings.py

import os
import json
import time
import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

# Load a lightweight, high quality local embedding model
# Downloads once (~90MB), then runs fully offline
model = SentenceTransformer("all-MiniLM-L6-v2")

def embed_texts(texts: list[str]) -> list:
    return model.encode(texts, show_progress_bar=False).tolist()

def embed_query(text: str) -> list:
    return model.encode([text]).tolist()[0]

def get_collection():
    client = chromadb.PersistentClient(path="./data/chroma_db")
    return client.get_or_create_collection(
        name="youtube_rag",
        metadata={"hnsw:space": "cosine"}
    )

def embed_and_store(chunks: list[dict]):
    collection = get_collection()

    existing = collection.count()
    if existing > 0:
        print(f"Already have {existing} chunks in ChromaDB. Skipping embedding.")
        return collection

    print(f"Embedding {len(chunks)} chunks locally...")

    batch_size = 50
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        texts = [chunk['text'] for chunk in batch]
        metadatas = [chunk['metadata'] for chunk in batch]
        ids = [f"chunk_{i + j}" for j in range(len(batch))]

        embeddings = embed_texts(texts)

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        print(f"  ✅ Stored chunks {i} to {i + len(batch)}")

    print(f"\n✅ Done! {collection.count()} chunks stored in ChromaDB.")
    return collection

def test_search(query: str, collection, n_results: int = 3):
    print(f"\n🔍 Query: '{query}'")
    print("-" * 50)

    query_vector = embed_query(query)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results
    )

    for i, (doc, metadata) in enumerate(zip(
        results['documents'][0],
        results['metadatas'][0]
    )):
        print(f"\nResult {i+1}:")
        print(f"  Source : {metadata['title']}")
        print(f"  URL    : {metadata['source']}")
        print(f"  Text   : {doc[:200]}...")

if __name__ == "__main__":
    print("=== Loading chunks from disk ===")
    with open("data/chunks.json", "r") as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunks from data/chunks.json")

    print("\n=== PHASE 2: Embedding + Storage ===")
    collection = embed_and_store(chunks)

    print("\n=== TEST: Semantic Search ===")
    test_search("how does backpropagation work", collection)
    test_search("what is a transformer architecture", collection)
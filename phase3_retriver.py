# phase3_retriever.py

import chromadb
from sentence_transformers import SentenceTransformer

# Load same embedding model (IMPORTANT — must match Phase 2)
model = SentenceTransformer("all-MiniLM-L6-v2")


# ─────────────────────────────────────────
# STEP 1: Load ChromaDB collection
# ─────────────────────────────────────────
def get_collection():
    client = chromadb.PersistentClient(path="./data/chroma_db")
    return client.get_collection("youtube_rag")


# ─────────────────────────────────────────
# STEP 2: Convert query → embedding
# ─────────────────────────────────────────
def embed_query(query: str):
    return model.encode([query]).tolist()[0]


# ─────────────────────────────────────────
# STEP 3: Retrieve relevant chunks
# ─────────────────────────────────────────
def retrieve(query: str, n_results: int = 5):
    collection = get_collection()

    query_vector = embed_query(query)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results
    )

    return results


# ─────────────────────────────────────────
# STEP 4: Pretty print results
# ─────────────────────────────────────────
def print_results(results):
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    for i, (doc, meta) in enumerate(zip(documents, metadatas)):
        print(f"\nResult {i+1}")
        print("-" * 50)
        print(f"📺 Title : {meta['title']}")
        print(f"🔗 URL   : {meta['source']}")
        print(f"🧠 Text  : {doc[:300]}...")


# ─────────────────────────────────────────
# RUN TEST
# ─────────────────────────────────────────
if __name__ == "__main__":
    query = input("Enter your question: ")

    results = retrieve(query)

    print_results(results)
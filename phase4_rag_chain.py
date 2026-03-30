# phase4_rag_chain.py

import os
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────
# SETUP
# ─────────────────────────────────────────
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"

# ─────────────────────────────────────────
# STEP 1: Load ChromaDB
# ─────────────────────────────────────────
def get_collection():
    chroma = chromadb.PersistentClient(path="./data/chroma_db")
    return chroma.get_collection("youtube_rag")

# ─────────────────────────────────────────
# STEP 2: Retrieve relevant chunks
# ─────────────────────────────────────────
def retrieve(query: str, n_results: int = 5):
    collection = get_collection()
    query_vector = embed_model.encode([query]).tolist()[0]
    return collection.query(
        query_embeddings=[query_vector],
        n_results=n_results
    )

# ─────────────────────────────────────────
# STEP 3: Build prompt with retrieved context
# ─────────────────────────────────────────
def build_prompt(query, results):
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    context = ""
    seen_sources = set()

    for i, (doc, meta) in enumerate(zip(documents, metadatas)):
        if meta['source'] in seen_sources:
            continue
        seen_sources.add(meta['source'])

        context += f"""
Source {i+1}:
Title: {meta['title']}
URL: {meta['source']}
Content: {doc}
"""

    return f"""
You are an AI assistant answering questions ONLY using the provided context.

Rules:
- Be clear and structured
- Explain concepts step-by-step
- Do NOT make up information
- If unsure, say you don't know

At the end:
- List UNIQUE sources properly formatted

Context:
{context}

Question: {query}

Answer:
"""

# ─────────────────────────────────────────
# STEP 4: Generate answer using Groq
# ─────────────────────────────────────────
def generate_answer(prompt):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )

    return response.choices[0].message.content

# ─────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("🎬 YouTube RAG Assistant (Karpathy's Channel)")
    print("Type 'exit' to quit\n")

    while True:
        query = input("Ask a question: ").strip()
        if not query:
            continue
        if query.lower() == "exit":
            break

        results = retrieve(query)
        prompt = build_prompt(query, results)
        answer = generate_answer(prompt)

        print("\n🤖 Answer:")
        print(answer)
        print("\n" + "="*60 + "\n")
# app.py

import os
import chromadb
import gradio as gr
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
# RAG LOGIC
# ─────────────────────────────────────────
def get_collection():
    chroma = chromadb.PersistentClient(path="./data/chroma_db")
    return chroma.get_collection("youtube_rag")

def retrieve(query: str, n_results: int = 5):
    collection = get_collection()
    query_vector = embed_model.encode([query]).tolist()[0]
    return collection.query(query_embeddings=[query_vector], n_results=n_results)

def build_prompt(query: str, results: dict) -> str:
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    context = ""
    for i, (doc, meta) in enumerate(zip(documents, metadatas)):
        context += f"\nSource {i+1}:\nTitle: {meta['title']}\nURL: {meta['source']}\nContent: {doc}\n"
    return f"""You are an AI assistant that answers questions based ONLY on the provided context from Andrej Karpathy's YouTube videos.
Answer clearly and in detail. Use markdown formatting — bold key terms, use bullet points where appropriate.
If the answer is not in the context, say "I don't have enough information about that in these videos."
At the end, always list which videos your answer came from under a '📺 Sources' section.

Context:
{context}

Question: {query}

Answer:"""

def generate_answer(prompt: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1024
    )
    return response.choices[0].message.content

def ask(message: str, history: list) -> str:
    if not message.strip():
        return "Please enter a question."
    results = retrieve(message)
    prompt = build_prompt(message, results)
    return generate_answer(prompt)

# ─────────────────────────────────────────
# CSS — Premium Research Tool Aesthetic
# ─────────────────────────────────────────
css = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Mono:wght@300;400;500&family=Lato:wght@300;400;700&display=swap');

:root {
    --bg-base: #080c14;
    --bg-surface: #0d1220;
    --bg-elevated: #111827;
    --bg-card: #131c2e;
    --border: rgba(255,255,255,0.06);
    --border-active: rgba(99,179,237,0.4);
    --accent-blue: #63b3ed;
    --accent-purple: #9f7aea;
    --accent-cyan: #4fd1c5;
    --accent-glow: rgba(99,179,237,0.15);
    --text-primary: #f0f4f8;
    --text-secondary: #8892a4;
    --text-muted: #4a5568;
    --font-display: 'Syne', sans-serif;
    --font-body: 'Lato', sans-serif;
    --font-mono: 'DM Mono', monospace;
}

* { box-sizing: border-box; }

body, .gradio-container {
    background: var(--bg-base) !important;
    font-family: var(--font-body) !important;
    color: var(--text-primary) !important;
}

/* Grid background texture */
.gradio-container::before {
    content: '';
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background-image:
        linear-gradient(rgba(99,179,237,0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(99,179,237,0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
}

.gradio-container { 
    max-width: 860px !important; 
    margin: 0 auto !important;
    padding: 24px 16px !important;
    position: relative;
    z-index: 1;
}

/* ── HEADER ── */
#rag-header {
    position: relative;
    padding: 40px 32px 32px;
    margin-bottom: 20px;
    background: linear-gradient(135deg, #0d1525 0%, #111827 50%, #0d1830 100%);
    border: 1px solid var(--border);
    border-radius: 20px;
    overflow: hidden;
    text-align: center;
}

#rag-header::before {
    content: '';
    position: absolute;
    top: -60px; left: 50%; transform: translateX(-50%);
    width: 300px; height: 200px;
    background: radial-gradient(ellipse, rgba(99,179,237,0.12) 0%, transparent 70%);
    pointer-events: none;
}

#rag-header::after {
    content: 'RAG';
    position: absolute;
    right: 24px; top: 16px;
    font-family: var(--font-mono);
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    color: var(--text-muted);
    background: var(--bg-elevated);
    padding: 4px 10px;
    border-radius: 100px;
    border: 1px solid var(--border);
}

.header-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(99,179,237,0.1);
    border: 1px solid rgba(99,179,237,0.2);
    border-radius: 100px;
    padding: 5px 14px;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    color: var(--accent-blue);
    letter-spacing: 0.08em;
    margin-bottom: 16px;
}

.header-badge::before {
    content: '';
    width: 6px; height: 6px;
    background: var(--accent-cyan);
    border-radius: 50%;
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(0.8); }
}

#rag-header h1 {
    font-family: var(--font-display) !important;
    font-size: 2.6rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.02em !important;
    line-height: 1.1 !important;
    margin: 0 0 12px !important;
    background: linear-gradient(135deg, #f0f4f8 0%, #63b3ed 50%, #9f7aea 100%);
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
}

#rag-header p {
    font-family: var(--font-body) !important;
    color: var(--text-secondary) !important;
    font-size: 0.95rem !important;
    font-weight: 300 !important;
    line-height: 1.6 !important;
    margin: 0 !important;
    max-width: 520px;
    margin: 0 auto !important;
}

#rag-header p strong {
    color: var(--accent-blue) !important;
    font-weight: 600 !important;
}

/* ── STATS BAR ── */
#stats-bar {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1px;
    background: var(--border);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    margin-bottom: 20px;
}

.stat-cell {
    background: var(--bg-surface);
    padding: 16px 12px;
    text-align: center;
    transition: background 0.2s;
}

.stat-cell:hover { background: var(--bg-elevated); }

.stat-value {
    display: block;
    font-family: var(--font-display);
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--accent-blue);
    margin-bottom: 3px;
    letter-spacing: -0.01em;
}

.stat-label {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    color: var(--text-muted);
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

/* ── CHATBOT ── */
.chatbot-wrap {
    background: var(--bg-surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    overflow: hidden;
    margin-bottom: 12px;
}

/* ── INPUT ROW ── */
#input-row {
    display: flex;
    gap: 8px;
    margin-bottom: 16px;
}

/* ── EXAMPLES ── */
#examples-section {
    background: var(--bg-surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px;
}

.examples-title {
    font-family: var(--font-mono);
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 12px;
}

/* Gradio overrides */
.message-wrap { padding: 16px !important; }

button.primary {
    background: linear-gradient(135deg, #3b82f6, #6366f1) !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: var(--font-display) !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.02em !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 15px rgba(99,102,241,0.3) !important;
}

button.primary:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(99,102,241,0.4) !important;
}

button.secondary {
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text-secondary) !important;
    font-family: var(--font-body) !important;
    transition: all 0.2s !important;
}

button.secondary:hover {
    border-color: rgba(239,68,68,0.4) !important;
    color: #fc8181 !important;
}

textarea, input[type="text"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
    font-family: var(--font-body) !important;
    font-size: 0.92rem !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}

textarea:focus, input[type="text"]:focus {
    border-color: var(--border-active) !important;
    box-shadow: 0 0 0 3px var(--accent-glow) !important;
    outline: none !important;
}

/* Chat bubbles */
.user { 
    background: linear-gradient(135deg, rgba(59,130,246,0.15), rgba(99,102,241,0.15)) !important;
    border: 1px solid rgba(99,102,241,0.2) !important;
    border-radius: 14px 14px 4px 14px !important;
    font-family: var(--font-body) !important;
}

.bot {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px 14px 14px 4px !important;
    font-family: var(--font-body) !important;
    line-height: 1.7 !important;
}

/* Example buttons */
.example {
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--accent-blue) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.78rem !important;
    transition: all 0.2s !important;
}

.example:hover {
    background: rgba(99,179,237,0.08) !important;
    border-color: rgba(99,179,237,0.3) !important;
    transform: translateY(-1px) !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--text-muted); border-radius: 4px; }

footer, .svelte-1rjryqp { display: none !important; }
"""

# ─────────────────────────────────────────
# UI
# ─────────────────────────────────────────
with gr.Blocks(title="Karpathy YouTube RAG") as demo:

    gr.HTML("""
    <div id="rag-header">
        <div class="header-badge">● LIVE · SEMANTIC SEARCH ENABLED</div>
        <h1>Karpathy YouTube RAG</h1>
        <p>
            Intelligent Q&A over <strong>Andrej Karpathy's</strong> complete YouTube library —
            ask anything about GPT, backpropagation, tokenizers, and neural networks.
        </p>
    </div>
    """)

    gr.HTML("""
    <div id="stats-bar">
        <div class="stat-cell">
            <span class="stat-value">10</span>
            <span class="stat-label">Videos</span>
        </div>
        <div class="stat-cell">
            <span class="stat-value">2,774</span>
            <span class="stat-label">Chunks</span>
        </div>
        <div class="stat-cell">
            <span class="stat-value">Llama 3.3</span>
            <span class="stat-label">LLM</span>
        </div>
        <div class="stat-cell">
            <span class="stat-value">MiniLM</span>
            <span class="stat-label">Embeddings</span>
        </div>
    </div>
    """)

    gr.ChatInterface(
        fn=ask,
        examples=[
            "How does backpropagation work?",
            "What is a transformer architecture?",
            "How do LLMs generate text?",
            "What is the purpose of tokenization?",
            "How does gradient descent optimize neural networks?",
            "What is the attention mechanism?",
        ],
        title="",
        description="",
        submit_btn="Ask →",
        stop_btn="Stop",
    )

if __name__ == "__main__":
    demo.launch(
        share=True,
        css=css,
        theme=gr.themes.Base(
            primary_hue="blue",
            secondary_hue="indigo",
            neutral_hue="slate",
            font=gr.themes.GoogleFont("Lato"),
        )
    )
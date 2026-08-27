"""
RAG chatbot: retrieval from FAISS + answer generation with LLM/rule-based fallback.
"""
import json
import pickle
import sys
from pathlib import Path

import faiss
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from ml.explainability.genai_explainer import generate_explanation_llm  # noqa: E402

VECTOR_DB_DIR = str(PROJECT_ROOT / "rag" / "vector_db")
EMBEDDINGS_DIR = str(PROJECT_ROOT / "rag" / "embeddings")

_index = faiss.read_index(f"{VECTOR_DB_DIR}/policy_index.faiss")
with open(f"{VECTOR_DB_DIR}/chunk_metadata.json") as f:
    _chunks = json.load(f)
with open(f"{EMBEDDINGS_DIR}/vectorizer.pkl", "rb") as f:
    _vectorizer = pickle.load(f)
with open(f"{EMBEDDINGS_DIR}/svd.pkl", "rb") as f:
    _svd = pickle.load(f)


def embed_query(question: str) -> np.ndarray:
    tfidf_vec = _vectorizer.transform([question])
    dense_vec = _svd.transform(tfidf_vec).astype("float32")
    faiss.normalize_L2(dense_vec)
    return dense_vec


def retrieve(question: str, top_k: int = 3) -> list[dict]:
    query_vec = embed_query(question)
    scores, indices = _index.search(query_vec, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = _chunks[idx]
        results.append({"text": chunk["text"], "source": chunk["source"], "relevance": round(float(score), 3)})
    return results


def build_rag_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    context = "\n\n".join(f"[Source: {c['source']}]\n{c['text']}" for c in retrieved_chunks)
    return f"""You are a helpful bank loan policy assistant. Answer using ONLY the context below.
If the context doesn't contain the answer, say you don't have that information.
Keep the answer concise (2-4 sentences).

Context:
{context}

Question: {question}

Answer:"""


def answer_rule_based(question: str, retrieved_chunks: list[dict]) -> str:
    if not retrieved_chunks:
        return "I don't have information on that in the current policy knowledge base."
    top = retrieved_chunks[0]
    return f"Based on our lending policy documents ({top['source']}): {top['text'][:400]}" + ("..." if len(top["text"]) > 400 else "")


def chat(question: str, top_k: int = 3, api_key: str | None = None) -> dict:
    retrieved = retrieve(question, top_k=top_k)
    prompt = build_rag_prompt(question, retrieved)
    llm_answer = generate_explanation_llm(prompt, api_key=api_key)
    if llm_answer:
        answer, source = llm_answer, "llm"
    else:
        answer, source = answer_rule_based(question, retrieved), "rule_based_fallback"
    return {"question": question, "answer": answer, "source": source, "retrieved_chunks": retrieved}

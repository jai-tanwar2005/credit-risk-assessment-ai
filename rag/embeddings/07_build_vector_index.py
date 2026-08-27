"""
Builds the RAG knowledge base: documents -> chunks -> embeddings -> FAISS index.
Uses TF-IDF + Truncated SVD (LSA) embeddings (no torch dependency needed).
"""
import glob
import json
import pickle
from pathlib import Path

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = str(PROJECT_ROOT / "rag" / "documents")
VECTOR_DB_DIR = str(PROJECT_ROOT / "rag" / "vector_db")
EMBEDDINGS_DIR = str(PROJECT_ROOT / "rag" / "embeddings")


def load_all_chunks() -> list[dict]:
    all_chunks = []
    for path in sorted(glob.glob(f"{DOCS_DIR}/*.txt")):
        with open(path) as f:
            text = f.read()
        source = path.split("/")[-1]
        raw_sections = [s.strip() for s in text.split("\n\n") if s.strip()]
        merged_sections = []
        buffer = ""
        for section in raw_sections:
            if len(section.split()) < 8:
                buffer += (section + "\n\n")
            else:
                merged_sections.append(buffer + section)
                buffer = ""
        if buffer:
            if merged_sections:
                merged_sections[-1] += "\n\n" + buffer
            else:
                merged_sections.append(buffer)
        for section in merged_sections:
            all_chunks.append({"text": section.strip(), "source": source})
    return all_chunks


def build_index():
    chunks = load_all_chunks()
    texts = [c["text"] for c in chunks]
    print(f"Loaded {len(texts)} chunks from {DOCS_DIR}")

    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(texts)

    n_components = min(128, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    dense_vectors = svd.fit_transform(tfidf_matrix).astype("float32")
    faiss.normalize_L2(dense_vectors)

    index = faiss.IndexFlatIP(dense_vectors.shape[1])
    index.add(dense_vectors)

    faiss.write_index(index, f"{VECTOR_DB_DIR}/policy_index.faiss")
    with open(f"{VECTOR_DB_DIR}/chunk_metadata.json", "w") as f:
        json.dump(chunks, f, indent=2)
    with open(f"{EMBEDDINGS_DIR}/vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open(f"{EMBEDDINGS_DIR}/svd.pkl", "wb") as f:
        pickle.dump(svd, f)

    print(f"Saved FAISS index ({index.ntotal} vectors) -> {VECTOR_DB_DIR}/policy_index.faiss")


if __name__ == "__main__":
    build_index()

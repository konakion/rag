from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from utils import load_techcorp_docs


def cosine_sims(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    q = query_vec / np.linalg.norm(query_vec)
    D = doc_vecs / np.linalg.norm(doc_vecs, axis=1, keepdims=True)
    return D @ q


def main() -> None:
    docs = load_techcorp_docs("docs")
    texts = [d.text for d in docs]

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    doc_vecs = model.encode(texts, convert_to_numpy=True)

    query = "distributed workforce policies"
    q_vec = model.encode([query], convert_to_numpy=True)[0]

    sims = cosine_sims(q_vec, doc_vecs)
    ranked = sorted(zip(docs, sims), key=lambda x: x[1], reverse=True)

    print(f"Semantic search\nQuery: {query}\n")
    for d, s in ranked[:5]:
        print(f"{s:.4f}  {d.path}")


if __name__ == "__main__":
    main()

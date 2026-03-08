from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return float(np.dot(a, b))


def main() -> None:
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    s1 = "Dogs are allowed in the office."
    s2 = "Pets can come to work."
    s3 = "Remote work is allowed for distributed teams."

    emb = model.encode([s1, s2, s3], convert_to_numpy=True)

    print("Similarity scores:")
    print(f"dogs vs pets   = {cosine_sim(emb[0], emb[1]):.4f}")
    print(f"dogs vs remote = {cosine_sim(emb[0], emb[2]):.4f}")
    print(f"pets vs remote = {cosine_sim(emb[1], emb[2]):.4f}")


if __name__ == "__main__":
    main()

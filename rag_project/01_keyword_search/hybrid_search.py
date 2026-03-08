from __future__ import annotations

import re
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils import load_techcorp_docs


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]+", text.lower())


def minmax(x: np.ndarray) -> np.ndarray:
    if np.allclose(x.max(), x.min()):
        return np.zeros_like(x)
    return (x - x.min()) / (x.max() - x.min())


def main() -> None:
    docs = load_techcorp_docs("docs")
    corpus = [d.text for d in docs]

    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(corpus)

    tokenized_docs = [tokenize(t) for t in corpus]
    bm25 = BM25Okapi(tokenized_docs)

    query = "furniture guidelines"
    q_vec = vectorizer.transform([query])
    tfidf_scores = cosine_similarity(q_vec, X).flatten()
    bm25_scores = bm25.get_scores(tokenize(query))

    tfidf_n = minmax(tfidf_scores)
    bm25_n = minmax(np.asarray(bm25_scores))

    w_tfidf = 0.5
    w_bm25 = 0.5
    hybrid = w_tfidf * tfidf_n + w_bm25 * bm25_n

    ranked = sorted(zip(docs, hybrid, tfidf_scores, bm25_scores), key=lambda x: x[1], reverse=True)

    print(f"Query: {query}\n")
    for d, h, t, b in ranked[:5]:
        print(f"hybrid={h:.4f}  tfidf={t:.4f}  bm25={b:.4f}  {d.path}")


if __name__ == "__main__":
    main()

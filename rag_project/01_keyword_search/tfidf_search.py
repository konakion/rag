from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils import load_techcorp_docs


def main() -> None:
    docs = load_techcorp_docs("docs")
    corpus = [d.text for d in docs]

    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(corpus)

    query = "furniture guidelines"
    q_vec = vectorizer.transform([query])

    sims = cosine_similarity(q_vec, X).flatten()

    ranked = sorted(zip(docs, sims), key=lambda x: x[1], reverse=True)
    print(f"Query: {query}\n")
    for d, s in ranked[:5]:
        print(f"{s:.4f}  {d.path}")


if __name__ == "__main__":
    main()

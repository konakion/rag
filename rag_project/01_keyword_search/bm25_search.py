from __future__ import annotations

import re
from rank_bm25 import BM25Okapi

from utils import load_techcorp_docs


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]+", text.lower())


def main() -> None:
    docs = load_techcorp_docs("docs")
    tokenized_docs = [tokenize(d.text) for d in docs]

    bm25 = BM25Okapi(tokenized_docs)

    query = "furniture guidelines"
    q_tokens = tokenize(query)
    scores = bm25.get_scores(q_tokens)

    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    print(f"Query: {query}\n")
    for d, s in ranked[:5]:
        print(f"{s:.4f}  {d.path}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import chromadb
from sentence_transformers import SentenceTransformer

from utils import load_techcorp_docs


def main() -> None:
    docs = load_techcorp_docs("docs")
    client = chromadb.Client()
    collection = client.get_or_create_collection(name="techcorp_docs")

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = model.encode([d.text for d in docs]).tolist()

    collection.add(
        ids=[d.doc_id for d in docs],
        documents=[d.text for d in docs],
        metadatas=[{"path": d.path} for d in docs],
        embeddings=embeddings,
    )

    query = "What is the reimbursement policy for home office setup?"
    q_emb = model.encode([query]).tolist()

    res = collection.query(
        query_embeddings=q_emb,
        n_results=3,
        include=["metadatas", "distances", "documents"],
    )

    print("Query:", query, "\n")
    for i in range(min(3, len(res["ids"][0]))):
        meta = res["metadatas"][0][i]
        dist = res["distances"][0][i]
        print(f"rank {i+1}: distance={dist:.4f}  path={meta.get('path')}")


if __name__ == "__main__":
    main()

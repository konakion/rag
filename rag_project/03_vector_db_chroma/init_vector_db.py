from __future__ import annotations

import chromadb
from sentence_transformers import SentenceTransformer


def main() -> None:
    client = chromadb.Client()
    collection = client.get_or_create_collection(name="techcorp_docs")

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    test_doc = "Dogs are allowed in the office on Fridays."
    emb = model.encode([test_doc]).tolist()

    collection.add(
        ids=["test_doc_1"],
        documents=[test_doc],
        embeddings=emb,
        metadatas=[{"source": "init_vector_db.py"}],
    )

    print("Inserted:", collection.count(), "document(s)")


if __name__ == "__main__":
    main()

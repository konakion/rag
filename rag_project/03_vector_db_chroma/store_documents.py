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

    print("Stored docs:", collection.count())


if __name__ == "__main__":
    main()

from __future__ import annotations

import chromadb
from sentence_transformers import SentenceTransformer


def main() -> None:
    handbook = """
# Employee Handbook (excerpt)

## Remote Work
TechCorp supports remote work for eligible roles. Employees must maintain reliable internet.

## Internet Speed Requirements
For video calls, minimum 25 Mbps down / 5 Mbps up is recommended.

## Security
Do not share credentials. Use approved VPN.

## Leave
Employees receive 10 paid sick days per year.
""".strip()

    client = chromadb.Client()
    col = client.get_or_create_collection("handbook_no_chunking")

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    emb = model.encode([handbook]).tolist()

    col.add(ids=["handbook_1"], documents=[handbook], embeddings=emb)

    query = "internet speed requirements"
    q_emb = model.encode([query]).tolist()

    res = col.query(query_embeddings=q_emb, n_results=1, include=["documents", "distances"])
    print("Returned document (no chunking) -> too much context:\n")
    print(res["documents"][0][0][:400], "...\n")
    print("distance:", res["distances"][0][0])


if __name__ == "__main__":
    main()

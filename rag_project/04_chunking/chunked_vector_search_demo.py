from __future__ import annotations

import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk(text: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


def main() -> None:
    handbook = """
# Employee Handbook (excerpt)

## Remote Work
TechCorp supports remote work for eligible roles. Employees must maintain reliable internet.

## Internet Speed Requirements
For video calls, minimum 25 Mbps down / 5 Mbps up is recommended.

## Security
Do not share credentials. Use approved VPN.

## Home Office Reimbursement
TechCorp reimburses approved home office equipment up to 500 EUR per year.
""".strip()

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    client = chromadb.Client()
    col_no = client.get_or_create_collection("no_chunking")
    col_yes = client.get_or_create_collection("with_chunking")

    col_no.add(ids=["doc_1"], documents=[handbook], embeddings=model.encode([handbook]).tolist())

    chunks = chunk(handbook)
    col_yes.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=model.encode(chunks).tolist(),
        metadatas=[{"chunk_index": i} for i in range(len(chunks))],
    )

    query = "internet speed requirements"
    q_emb = model.encode([query]).tolist()

    r1 = col_no.query(query_embeddings=q_emb, n_results=1, include=["documents"])
    r2 = col_yes.query(query_embeddings=q_emb, n_results=2, include=["documents", "metadatas"])

    print("NO chunking (returns too much):\n")
    print(r1["documents"][0][0][:250], "...\n")

    print("WITH chunking (focused chunks):\n")
    for i in range(2):
        print(f"rank {i+1} meta={r2['metadatas'][0][i]}:\n{r2['documents'][0][i]}\n")


if __name__ == "__main__":
    main()

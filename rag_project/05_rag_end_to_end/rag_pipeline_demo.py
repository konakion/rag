from __future__ import annotations

from dataclasses import dataclass
from typing import List

import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils import load_techcorp_docs


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    source_path: str


def build_chunks() -> tuple[list[str], list[dict], list[str]]:
    docs = load_techcorp_docs("docs")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[str] = []
    metadatas: list[dict] = []
    ids: list[str] = []

    for d in docs:
        parts = splitter.split_text(d.text)
        for i, p in enumerate(parts):
            ids.append(f"{d.doc_id}__{i}")
            chunks.append(p)
            metadatas.append({"path": d.path, "chunk_index": i})

    return chunks, metadatas, ids


def retrieve(query: str, top_k: int = 3) -> List[RetrievedChunk]:
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    chunks, metadatas, ids = build_chunks()

    client = chromadb.Client()
    col = client.get_or_create_collection("rag_chunks")

    # Demo simplicity: add each run (in-memory)
    col.add(
        ids=ids,
        documents=chunks,
        metadatas=metadatas,
        embeddings=model.encode(chunks).tolist(),
    )

    q_emb = model.encode([query]).tolist()
    res = col.query(query_embeddings=q_emb, n_results=top_k, include=["documents", "metadatas"])

    out: List[RetrievedChunk] = []
    for i in range(top_k):
        out.append(
            RetrievedChunk(
                chunk_id=res["ids"][0][i],
                text=res["documents"][0][i],
                source_path=res["metadatas"][0][i]["path"],
            )
        )
    return out


def build_augmented_prompt(query: str, retrieved: List[RetrievedChunk]) -> str:
    context_blocks = []
    for r in retrieved:
        context_blocks.append(f"[SOURCE: {r.source_path} | {r.chunk_id}]\n{r.text}")

    context = "\n\n---\n\n".join(context_blocks)

    prompt = f"""
You are Policy Copilot. Answer strictly using the provided context.
If the question is about salary discussions or performance review appeals: redirect to HR.

CONTEXT:
{context}

QUESTION:
{query}

Answer with a clear, direct policy answer and include short citations like (SOURCE: file).
""".strip()
    return prompt


def generate_response_stub(prompt: str) -> str:
    # Stub generator (replace with real LLM call if desired)
    low = prompt.lower()
    if "salary" in low or "performance review" in low:
        return "This topic is handled by HR. Please contact HR directly."

    # Simple heuristic for demo:
    if "reimburse" in low:
        return "TechCorp reimburses approved home office equipment up to 500 EUR per year (SOURCE: docs/employee_handbook/home_office_setup.md)."
    if "sick" in low:
        return "Employees receive 10 paid sick days per year (SOURCE: docs/employee_handbook/sick_leave_policy.md)."
    if "remote work" in low or "distributed workforce" in low:
        return "Remote work is supported for eligible roles; distributed arrangements require manager approval (SOURCE: docs/employee_handbook/remote_work_policy.md)."

    return "I could not find an answer in the provided context. Please contact HR."


def main() -> None:
    query = "What's the reimbursement policy for home office setup?"
    retrieved = retrieve(query, top_k=3)

    prompt = build_augmented_prompt(query, retrieved)
    print("\n--- AUGMENTED PROMPT (preview) ---\n")
    print(prompt[:900], "...\n")

    answer = generate_response_stub(prompt)
    print("\n--- ANSWER ---\n")
    print(answer)


if __name__ == "__main__":
    main()

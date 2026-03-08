from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter


def main() -> None:
    doc = (
        "TechCorp supports remote work for eligible roles. "
        "Internet speed requirements for video calls: minimum 25 Mbps down / 5 Mbps up. "
        "Security: use approved VPN and do not share credentials. "
        "Home office reimbursements cover desk, chair, monitor up to 500 EUR per year."
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_text(doc)
    for i, c in enumerate(chunks, 1):
        print(f"\n--- chunk {i} ---\n{c}")


if __name__ == "__main__":
    main()

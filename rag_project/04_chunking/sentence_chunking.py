from __future__ import annotations

import spacy


def main() -> None:
    nlp = spacy.load("en_core_web_sm")

    doc_text = (
        "Dogs are allowed in the office on Fridays. "
        "Pets must be supervised. "
        "Remote work is supported for eligible roles. "
        "Reimbursements cover desk and chair up to 500 EUR per year."
    )

    doc = nlp(doc_text)
    sentences = [sent.text.strip() for sent in doc.sents]

    for i, s in enumerate(sentences, 1):
        print(f"{i}: {s}")


if __name__ == "__main__":
    main()

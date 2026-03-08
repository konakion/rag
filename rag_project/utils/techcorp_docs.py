from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class Doc:
    doc_id: str
    path: str
    text: str


def load_techcorp_docs(root: str | Path) -> List[Doc]:
    root = Path(root)
    md_files = sorted(root.rglob("*.md"))
    docs: List[Doc] = []
    for p in md_files:
        text = p.read_text(encoding="utf-8")
        rel = p.relative_to(root).as_posix()
        doc_id = rel.replace("/", "__").replace(".md", "")
        docs.append(Doc(doc_id=doc_id, path=rel, text=text))
    return docs

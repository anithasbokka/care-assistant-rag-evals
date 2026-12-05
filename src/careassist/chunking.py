"""Section-aware chunking for markdown policy documents.

Policy documents are written as short titled sections, and an agent's question
almost always maps to one section. Chunking on headings (instead of a fixed
character window) keeps each rule intact and gives every chunk a stable,
human-readable source id that the answer can cite.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # unique per chunk: "<doc>#<section>" or "<doc>#<section>-<n>"
    source_id: str  # citation target: "<doc>#<section>"
    doc_id: str
    title: str
    section: str
    text: str  # body only; this is what the generator may quote

    @property
    def indexed_text(self) -> str:
        """Body prefixed with its title and heading, so retrieval sees the context."""
        return f"{self.title}. {self.section}. {self.text}"


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def _windows(words: list[str], max_words: int, overlap: int) -> list[list[str]]:
    if len(words) <= max_words:
        return [words]
    step = max_words - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(words[start : start + max_words])
        if start + max_words >= len(words):
            break
    return out


def chunk_markdown(doc_id: str, markdown: str, *, max_words: int = 120, overlap: int = 30) -> list[Chunk]:
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")

    title = doc_id
    sections: list[tuple[str, list[str]]] = [("Overview", [])]
    for line in markdown.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            sections.append((line[3:].strip(), []))
        else:
            sections[-1][1].append(line)

    chunks: list[Chunk] = []
    for heading, lines in sections:
        body = " ".join(" ".join(lines).split())
        if not body:
            continue
        source_id = f"{doc_id}#{slugify(heading)}"
        windows = _windows(body.split(), max_words, overlap)
        for n, words in enumerate(windows):
            chunk_id = source_id if len(windows) == 1 else f"{source_id}-{n}"
            chunks.append(Chunk(chunk_id, source_id, doc_id, title, heading, " ".join(words)))
    return chunks


def load_corpus(docs_dir: str | Path, **kwargs) -> list[Chunk]:
    paths = sorted(Path(docs_dir).glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"no .md documents found in {docs_dir}")
    chunks: list[Chunk] = []
    for path in paths:
        chunks.extend(chunk_markdown(path.stem, path.read_text(encoding="utf-8"), **kwargs))
    return chunks

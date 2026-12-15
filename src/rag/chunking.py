"""Load extracted tender text and split it into chunks for indexing.

The extracted .txt files have one paragraph or table row per line.
Strategy: pack whole lines into chunks of up to MAX_WORDS words.
- A chunk ends early at a heading once it holds MIN_WORDS, so a chunk covers
  one topic and normally starts at its heading. No overlap across a heading.
- When a chunk ends because it is full (mid-section), the next one repeats the
  last few lines (overlap) so a fact split across the boundary stays whole.
- Each chunk is labelled with the heading in force at its first new line, because
  section numbers were lost in extraction and the heading is our best citation.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

MAX_WORDS = 250
OVERLAP_WORDS = 40
MIN_WORDS = 80  # a chunk may end at a heading only once it has this many words


@dataclass(frozen=True)
class Document:
    id: str
    code: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str  # "<doc id>#<n>", stable across re-indexing
    doc_id: str
    doc_code: str
    doc_title: str
    section: str  # nearest heading above the chunk, "" if none
    index: int
    text: str


def load_documents(dataset_dir: Path) -> list[Document]:
    manifest = yaml.safe_load((dataset_dir / "documents.yaml").read_text(encoding="utf-8"))
    docs = []
    for entry in manifest:
        text_file = dataset_dir / "text" / f"{entry['id']}.txt"
        docs.append(
            Document(
                id=entry["id"],
                code=entry["code"],
                title=entry["title"],
                text=text_file.read_text(encoding="utf-8") if text_file.exists() else "",
            )
        )
    return docs


# Small words that may stay lowercase in a title ("Use of eTenders").
_MINOR_WORDS = {"a", "an", "and", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"}


def unreadable_titles(docs: list[Document]) -> list[str]:
    """Titles of documents with no extracted text (e.g. scanned PDFs needing OCR)."""
    return [d.title for d in docs if not d.text.strip()]


def is_heading(line: str) -> bool:
    """Guess whether a line is a heading.

    Short, not a table row, no sentence punctuation at the end, no URL, and
    written like a title: most significant words start with a capital or digit.
    "Further information is available at our website www.x.ie" fails the last test.
    """
    stripped = line.strip()
    words = stripped.split()
    if not 0 < len(words) <= 10:
        return False
    if "|" in stripped or "www." in stripped or "http" in stripped or "@" in stripped:
        return False
    if stripped.endswith((".", ",", ";", ":")):
        return False
    significant = [w for w in words if w.lower() not in _MINOR_WORDS]
    capitalised = sum(1 for w in significant if w[0].isupper() or w[0].isdigit())
    return len(words) <= 3 or capitalised / len(significant) >= 0.6


def _split_long_line(line: str, max_words: int) -> list[str]:
    """A single paragraph longer than max_words is cut into word windows."""
    words = line.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def chunk_document(
    doc: Document,
    max_words: int = MAX_WORDS,
    overlap_words: int = OVERLAP_WORDS,
    min_words: int = MIN_WORDS,
) -> list[Chunk]:
    # Each line: (text, heading in force at that point, is it a heading itself).
    lines: list[tuple[str, str, bool]] = []
    section = ""
    for raw in doc.text.splitlines():
        if not raw.strip():
            continue
        heading = is_heading(raw)
        if heading:
            section = raw.strip()
        for piece in _split_long_line(raw.strip(), max_words):
            lines.append((piece, section, heading))

    def n_words(i: int) -> int:
        return len(lines[i][0].split())

    chunks: list[Chunk] = []
    start = fresh = 0  # fresh = first line not already in the previous chunk (overlap excluded)
    while start < len(lines):
        end, words = start, 0
        while end < len(lines):
            if words and words + n_words(end) > max_words:
                break  # chunk is full
            if words >= min_words and lines[end][2]:
                break  # topic changes here
            words += n_words(end)
            end += 1
        n = len(chunks)
        chunks.append(
            Chunk(
                id=f"{doc.id}#{n}",
                doc_id=doc.id,
                doc_code=doc.code,
                doc_title=doc.title,
                section=lines[fresh][1],
                index=n,
                text="\n".join(text for text, _, _ in lines[start:end]),
            )
        )
        if end >= len(lines):
            break
        fresh = end
        if lines[end][2]:
            start = end  # ended at a heading: new topic, no overlap
            continue
        # Ended because full: step back over trailing lines worth up to overlap_words.
        back, overlap = end, 0
        while back - 1 > start and overlap + n_words(back - 1) <= overlap_words:
            back -= 1
            overlap += n_words(back)
        start = back
    return chunks

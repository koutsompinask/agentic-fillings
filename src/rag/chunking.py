"""Load extracted document text and split it into chunks for indexing.

The extracted .txt files have one paragraph or table row per line.
Strategy: pack whole lines into chunks of up to MAX_WORDS words.
- A chunk ends early at a heading once it holds MIN_WORDS, so a chunk covers
  one topic and normally starts at its heading. No overlap across a heading.
- When a chunk ends because it is full (mid-section), the next one repeats the
  last few lines (overlap) so a fact split across the boundary stays whole.
- Optionally (`carry_headers`; on in the app), a chunk that starts inside a table repeats
  the table's header line(s) at its top, because the years, units and column names are
  often only in the first chunk of a long table, and a row without them cannot be read.
- Optionally (`carry_units`; on in the app), a chunk of table rows that does not state its
  unit gets the nearest unit statement above it, e.g. "(in millions)", worded as coming
  from earlier in the filing, because a row cannot be read as dollars without it.
- Carried lines are added on top of MAX_WORDS, so such a chunk can be longer (by up to about
  40 words). They are copies: the same line stays in the chunk that has it.
- Each chunk is labelled with the heading in force at its first new line, because
  section numbers were lost in extraction and the heading is our best citation.
"""

import re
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


# Small words that may stay lowercase in a title ("Use of Proceeds").
_MINOR_WORDS = {"a", "an", "and", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"}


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


_YEAR = re.compile(r"\b20\d\d\b")
_UNITS = re.compile(
    r"\b(?:in|of) (?:millions|thousands|billions)\b|\b(?:dollars|amounts) in\b", re.I
)
_AMOUNT = re.compile(r"^[$(\s]*\d{1,3}(?:,\d{3})+")  # a data cell such as "13,371" or "$ 1,014"
# A parenthetical such as "(in millions)", "(Dollars in millions, except per share data)",
# "(MILLIONS)" or "(millions of dollars)".
_UNIT = re.compile(r"\([^()|]*\b(?:millions|thousands|billions)\b[^()|]*\)", re.I)
# Units of other things must not replace the dollar unit: "(Shares in millions)", barrels.
_NOT_DOLLARS = re.compile(r"\bshares in\b|\bbarrels\b|\bunits\b|\bcubic\b|\bdaily\b", re.I)
MIN_TABLE_ROWS = 3  # a chunk with fewer rows is mostly prose, where a unit would mislead
MAX_HEADER_LINES = 3  # JPMorgan stacks up to three header lines over one table


def is_table_header(line: str) -> bool:
    """Guess whether a table row names the columns rather than holding data.

    A header has years ("2025 | 2024"), a unit ("(in millions)"), or at least three short
    cells without digits ("EMEA | Latin America | North America"), and no amounts.
    """
    cells = [c.strip() for c in line.split("|")]
    if len(cells) < 2 or any(_AMOUNT.match(c) or len(c.split()) > 14 for c in cells):
        return False  # a long cell is a description (an exhibit list), not a column name
    if len(_YEAR.findall(line)) >= 2 or _UNITS.search(line):
        return True
    return len(cells) >= 3 and all(
        c and len(c.split()) <= 6 and not re.search(r"\d", c) for c in cells
    )


def _header_in_force(lines: list[tuple[str, str, bool]]) -> list[list[str]]:
    """For each line, the table header line(s) that apply to it, empty outside a table.

    A header stays in force over data rows and short headings ("Liabilities" in the middle of
    a balance sheet); a prose line (no "|", 15+ words) means the table is over.
    """
    in_force: list[list[str]] = []
    current: list[str] = []
    previous_was_header = False
    for text, _, _ in lines:
        in_force.append(list(current))
        if "|" in text and is_table_header(text):
            current = [*current, text][-MAX_HEADER_LINES:] if previous_was_header else [text]
            previous_was_header = True
            continue
        previous_was_header = False
        if "|" not in text and len(text.split()) >= 15:
            current = []
    return in_force


def _unit_in_force(lines: list[tuple[str, str, bool]]) -> list[str]:
    """For each line, the last unit statement above it ("" before the first one)."""
    in_force: list[str] = []
    current = ""
    for text, _, _ in lines:
        in_force.append(current)
        found = [u for u in _UNIT.findall(text) if not _NOT_DOLLARS.search(u)]
        if found:
            current = found[-1]
    return in_force


def _with_carried_unit(body: list[str], unit: str) -> list[str]:
    """Put the unit on top of a table chunk that does not state one itself."""
    rows = sum(1 for t in body if "|" in t and re.search(r"\d", t))
    if not unit or rows < MIN_TABLE_ROWS or any(_UNIT.search(t) for t in body):
        return body
    return [f"Unit stated earlier in this filing: {unit}", *body]


def _with_carried_header(
    lines: list[tuple[str, str, bool]], in_force: list[list[str]], start: int, end: int
) -> list[str]:
    """The chunk's lines, with the header of the table it starts in put on top if missing."""
    body = [text for text, _, _ in lines[start:end]]
    first_row = next((i for i in range(start, end) if "|" in lines[i][0]), None)
    if first_row is None or is_table_header(lines[first_row][0]):
        return body
    missing = [h for h in in_force[first_row] if h not in body]
    return [*missing, *body]


def _split_long_line(line: str, max_words: int) -> list[str]:
    """A single paragraph longer than max_words is cut into word windows."""
    words = line.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def _body(
    lines: list[tuple[str, str, bool]],
    headers: list[list[str]],
    units: list[str],
    start: int,
    end: int,
) -> list[str]:
    body = (
        _with_carried_header(lines, headers, start, end)
        if headers
        else [text for text, _, _ in lines[start:end]]
    )
    return _with_carried_unit(body, units[start]) if units else body


def chunk_document(
    doc: Document,
    max_words: int = MAX_WORDS,
    overlap_words: int = OVERLAP_WORDS,
    min_words: int = MIN_WORDS,
    carry_headers: bool = False,
    carry_units: bool = False,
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

    in_force = _header_in_force(lines) if carry_headers else []
    units = _unit_in_force(lines) if carry_units else []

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
                text="\n".join(_body(lines, in_force, units, start, end)),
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

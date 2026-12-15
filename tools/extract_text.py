# /// script
# requires-python = ">=3.12"
# dependencies = ["pymupdf", "python-docx", "openpyxl"]
# ///
"""Turn a tender pack (pdf, docx, xlsx, doc) into plain text.

Prints quality stats (words, tables, pages without text) so extraction problems are visible.
Reads <dataset>/raw/, writes one .txt per document to <dataset>/text/
and prints quality stats.

Run:  uv run extract_text.py [dataset_dir]
      default dataset: data/tenders/foyle-ferry-2026 (repo root)
.doc files are converted first with LibreOffice (needs `libreoffice` on PATH).
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import docx
import openpyxl
import pymupdf

REPO = Path(__file__).resolve().parents[2]
DATASET = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data/tenders/foyle-ferry-2026"
RAW = DATASET / "raw"
OUT = DATASET / "text"


def pdf_text(path: Path) -> tuple[str, str]:
    doc = pymupdf.open(path)
    pages = [p.get_text() for p in doc]
    # A page with an image but (almost) no text is probably scanned -> needs OCR.
    empty = sum(1 for t in pages if len(t.strip()) < 50)
    return "\n\f\n".join(pages), f"{len(pages)} pages, {empty} without text"


def docx_text(path: Path) -> tuple[str, str]:
    d = docx.Document(path)
    # Walk the body in document order, so tables stay next to the text
    # that introduces them (d.paragraphs alone silently drops tables).
    parts: list[str] = []
    n_tables = 0
    for block in d.element.body.iterchildren():
        tag = block.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = "".join(t.text or "" for t in block.iter() if t.tag.endswith("}t"))
            if text.strip():
                parts.append(text)
        elif tag == "tbl":
            n_tables += 1
            table = docx.table.Table(block, d)
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                # merged cells repeat; drop consecutive duplicates
                dedup = [c for i, c in enumerate(cells) if i == 0 or c != cells[i - 1]]
                parts.append(" | ".join(dedup))
    return "\n".join(parts), f"{n_tables} tables"


def xlsx_text(path: Path) -> tuple[str, str]:
    wb = openpyxl.load_workbook(path, data_only=True)
    parts = []
    for ws in wb.worksheets:
        parts.append(f"## sheet: {ws.title}")
        for row in ws.iter_rows(values_only=True):
            if any(v is not None for v in row):
                parts.append(" | ".join("" if v is None else str(v) for v in row))
    return "\n".join(parts), f"{len(wb.worksheets)} sheets"


def convert_doc(path: Path, out_dir: Path) -> Path:
    subprocess.run(
        ["libreoffice", "--headless", "--convert-to", "docx", "--outdir", str(out_dir), str(path)],
        check=True,
        capture_output=True,
        timeout=120,
    )
    return out_dir / (path.stem + ".docx")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    # LibreOffice output, discarded. Not in /tmp: snap-packaged LibreOffice can't write there.
    tmp = Path(tempfile.mkdtemp(dir=DATASET))
    try:
        extract_all(tmp)
    finally:
        shutil.rmtree(tmp)


def extract_all(tmp: Path) -> None:
    print(f"{'file':<62} {'words':>7}  notes")
    for path in sorted(RAW.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                text, note = pdf_text(path)
            elif suffix == ".docx":
                text, note = docx_text(path)
            elif suffix == ".xlsx":
                text, note = xlsx_text(path)
            elif suffix == ".doc":
                text, note = docx_text(convert_doc(path, tmp))
                note += " (via LibreOffice)"
            else:
                continue
        except Exception as exc:  # noqa: BLE001  one bad file must not stop the batch; it is reported
            print(f"{path.name[:62]:<62} {'FAIL':>7}  {exc!r}")
            continue
        (OUT / (path.stem + ".txt")).write_text(text, encoding="utf-8")
        print(f"{path.name[:62]:<62} {len(text.split()):>7}  {note}")


if __name__ == "__main__":
    main()

"""Turn an inline-XBRL 10-K (HTML) into plain text, keeping tables as `cell | cell` rows."""

import re
import warnings
from pathlib import Path

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from bs4.element import NavigableString

# Cells that are only formatting: currency signs, brackets, percent signs.
_NOISE = {"$", ")", "%", "(", ""}
_BLOCKS = ["p", "div", "br", "li", "h1", "h2", "h3", "h4", "table"]
_PAGE_FURNITURE = re.compile(r"\d{1,3}|Table of Contents")


def html_to_text(html: bytes) -> tuple[str, int]:
    """Return the text and the number of tables found."""
    with warnings.catch_warnings():
        # Filings are XHTML; the HTML parser handles them (verified against the XML parser's text).
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    for header in soup.find_all(re.compile(r"^ix:header$")):  # hidden XBRL metadata
        header.decompose()
    n_tables = len(soup.find_all("table"))
    for row in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]
        row.replace_with(NavigableString(" | ".join(c for c in cells if c not in _NOISE) + "\n"))
    for tag in soup.find_all(_BLOCKS):
        tag.append(NavigableString("\n"))
    lines = (re.sub(r"[ \t\xa0]+", " ", line).strip() for line in soup.get_text().splitlines())
    kept = [line for line in lines if line and not _PAGE_FURNITURE.fullmatch(line)]
    return "\n".join(kept), n_tables


def extract_all(raw_dir: Path, text_dir: Path) -> None:
    text_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(raw_dir.glob("*.htm")):
        text, n_tables = html_to_text(path.read_bytes())
        (text_dir / f"{path.stem}.txt").write_text(text, encoding="utf-8")
        print(f"{path.stem:10} {len(text.split()):>8,} words  {n_tables:>4} tables")

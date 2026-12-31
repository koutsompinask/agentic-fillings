# 0001. Upload formats: HTML and plain text

Status: proposed (2026-12-31)

## Context
The corpus is ten inline-XBRL 10-K filings as HTML. `tools/sec_10k/extract.py` turns them into
text with table rows as `cell | cell`, and the chunker is tuned for that shape (headings, table
headers and units carried across chunks). Every baseline was measured on it. An upload is the
first input we do not control (threat model, entry point 1).

## Decision
Accept HTML (including inline XBRL) and plain text only. The type is decided from the content
(a parse attempt and a check for binary bytes), not from the file name or the declared type.
Reject, before any paid call: over the size limit (default 10 MB), empty, not valid UTF-8 or a
known text encoding, no extractable text, or binary. The extractor moves from `tools/` into
`src/rag` so the worker and the dataset tool share it.

## Consequences
- Uploads have the same shape as the measured corpus, so existing results say something about
  them. For other documents (contracts, reports) they say nothing; the README must say so.
- No PDF parser, which removes a large class of parser bugs and scanned-page failures.
- Parsing HTML with `lxml` is still untrusted-input parsing: size limit, no network access and
  no entity expansion from external files.

## Alternatives
- PDF: needs layout and table recovery, so quality would be unmeasured. Revisit as 0.5.x if a real
  reader needs it, with its own evaluation.
- Trust the file extension or declared type: trivially wrong or spoofed.

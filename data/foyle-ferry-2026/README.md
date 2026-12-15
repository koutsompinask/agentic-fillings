# Foyle Ferry tender (2026)

First test dataset for the flagship document-intelligence project.

| | |
|---|---|
| Buyer | Donegal County Council, Ireland |
| Subject | Roll on/roll off ferry service, Greencastle to Magilligan Point (service concession) |
| Procedure | Competitive with negotiation, single stage |
| Tender deadline | 15 January 2027, 4pm |
| Source | eTenders, resourceId 9673077: https://www.etenders.gov.ie/epps/cft/listContractDocuments.do?resourceId=9673077 |
| Downloaded | 2026-12-11, anonymous public download |

## Layout

- `raw/`: the tender pack as published, renamed for readability. Source of truth.
- `text/`: plain text extracted from `raw/` by `phase2/dataset_tools/extract_text.py`.
  Committed so other machines can use it without LibreOffice. Regenerate after changing the extractor.
- `qa.yaml`: golden question-and-answer set (v0, 17 questions) for evaluation.

## Known extraction issues

- `appendix-b-harbour-byelaws.pdf` is scanned: 54 pages, no text layer. Needs OCR.
- The criterion A cost formula loses its fraction ("4000 x A  B").
- Section numbering in the RFT is lost, so cite by heading, not number.
- `appendix-c` changes its column layout from 2024 (TOTAL PAX becomes POB).
- `appendix-d` is legacy `.doc`; extraction converts it with LibreOffice.

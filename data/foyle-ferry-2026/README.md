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

## Getting the documents

The documents are copyright of Donegal County Council. I could not find reuse terms
for eTenders documents, so they are not redistributed here. Download the pack from the
source link above (the tender may be withdrawn after its deadline), save the files in
`raw/` under the names below, then run `uv run tools/extract_text.py`.

SHA-256 of the files used for the published results:

```
356eb04e96f37c68a5b328a4f51d32e1ba1090c750f17a9fd6972193e7cf810c  appendix-a-requirements.docx
1d0005120cd9fdfcb688c4b0297c9dbbdd48ec76126e0ac97aace2ecb0e63076  appendix-c-ferry-traffic-2022-2026.xlsx
2d7a2e6b263b3cce1931abbf3d05a4ce1a4e32eef2447491b82e1b69e4a655af  appendix-d-draft-contract.doc
d52af87924c2f7024cb758e483f04e8d95b92086fb5a51e56edcec413d7838d5  rft.docx
1139bf459e2d5c4549fd44f008288ac902ac8473716489450a47e63caa43a3c7  trd.docx
```

## Layout

- `raw/`: the tender pack as published, renamed for readability. **Not in this repo.**
- `text/` (**not in this repo**): plain text extracted from `raw/` by `tools/extract_text.py`.
- `qa.yaml`: golden question-and-answer set (v0, 16 questions) for evaluation. Drafted by
  Claude from the documents and checked against them; not written by a procurement expert.

## Known extraction issues

- The criterion A cost formula loses its fraction ("4000 x A  B").
- Section numbering in the RFT is lost, so cite by heading, not number.
- `appendix-c` changes its column layout from 2024 (TOTAL PAX becomes POB).
- `appendix-d` is legacy `.doc`; extraction converts it with LibreOffice.

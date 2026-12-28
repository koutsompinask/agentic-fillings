from rag.chunking import Document, chunk_document, is_heading, is_table_header, load_documents
from rag.config import DEFAULT_DATASET_DIR
from tests.markers import requires_dataset


def doc(text: str) -> Document:
    return Document(id="d", code="D", title="Doc", text=text)


def test_heading_detection() -> None:
    assert is_heading("Risk Factors")
    assert not is_heading("Issue Date | 10th December 2026")  # table row
    assert not is_heading("Investors should note that:")  # lead-in sentence
    assert not is_heading("This sentence is a normal paragraph.")


def test_short_document_is_one_chunk_with_section() -> None:
    chunks = chunk_document(doc("Insurance\nPublic Liability is EUR 6.5m."))
    assert len(chunks) == 1
    assert chunks[0].section == "Insurance"
    assert chunks[0].id == "d#0"


def test_chunks_respect_max_words_and_overlap() -> None:
    lines = [f"Line {i} has exactly six words." for i in range(100)]  # 6 words each
    chunks = chunk_document(doc("\n".join(lines)), max_words=60, overlap_words=12)
    assert all(len(c.text.split()) <= 60 for c in chunks)
    # Overlap: the last line of one chunk reappears at the start of the next.
    first_last_line = chunks[0].text.splitlines()[-1]
    assert first_last_line in chunks[1].text.splitlines()
    # Nothing lost: every line appears in some chunk.
    joined = "\n".join(c.text for c in chunks)
    assert all(line in joined for line in lines)


def test_overlong_paragraph_is_split() -> None:
    chunks = chunk_document(doc(" ".join(["word."] * 500)), max_words=100, overlap_words=0)
    assert len(chunks) == 5
    assert all(len(c.text.split()) <= 100 for c in chunks)


def test_empty_document_has_no_chunks() -> None:
    assert chunk_document(doc("")) == []


@requires_dataset
def test_real_dataset_loads() -> None:
    docs = {d.code: d for d in load_documents(DEFAULT_DATASET_DIR)}
    assert len(docs) == 10
    assert {"APPLE", "AMAZON", "JPMORGAN"} <= set(docs)
    assert all(d.text.strip() for d in docs.values())
    assert "Total net sales" in docs["APPLE"].text  # table rows survive extraction


def test_heading_detector_rejects_sentences_and_urls() -> None:
    assert not is_heading(
        "Further information is available at our corporate website www.donegalcoco.ie"
    )
    assert is_heading("Use of Proceeds")
    assert is_heading("Tax compliance, Financial Capacity and Insurances")
    assert is_heading("2.7. Harbour and Navigational Requirements")
    assert is_heading("10.RELIEF EVENTS and FORCE MAJEURE")


def test_chunk_starts_at_heading_and_is_labelled_with_it() -> None:
    body_a = " ".join(["alpha"] * 100)
    body_b = " ".join(["bravo"] * 100)
    chunks = chunk_document(doc(f"Insurance\n{body_a}\nDuration\n{body_b}"), min_words=80)
    assert [c.section for c in chunks] == ["Insurance", "Duration"]
    assert chunks[1].text.splitlines()[0] == "Duration"  # starts at the heading
    assert "alpha" not in chunks[1].text  # no overlap across a heading


def test_small_sections_are_merged_until_min_words() -> None:
    chunks = chunk_document(doc("One\nshort text here.\nTwo\nmore short text."), min_words=80)
    assert len(chunks) == 1


TABLE = (
    "The following table shows liabilities at year end:\n"
    "(in millions) | December 31, 2025 | December 31, 2024\n"
    "Accounts payable | 13,371 | 12,474\n"
    "Accrued liabilities | 13,279 | 10,723\n"
    "Deferred revenue | 3,424 | 3,168\n"
    "Total current liabilities | 31,714 | 28,821\n"
)


def test_header_lines_are_recognised() -> None:
    assert is_table_header("(in millions) | December 31, 2025 | December 31, 2024")
    assert is_table_header("2025 | 2024 | 2023")
    assert is_table_header("EMEA | Latin America | North America")
    assert not is_table_header("Accounts payable | 13,371 | 12,474")
    assert not is_table_header("Total | $ 1,014 | 2025")
    assert not is_table_header("10.16 | " + "A long description of an exhibit " * 3 + "2024, 2025")
    assert not is_table_header("Not a table row 2025 2024")


def test_a_chunk_that_starts_inside_a_table_gets_the_header_on_top() -> None:
    chunks = chunk_document(
        doc(TABLE), max_words=22, overlap_words=0, min_words=5, carry_headers=True
    )
    assert len(chunks) > 1
    header = "(in millions) | December 31, 2025 | December 31, 2024"
    assert chunks[0].text.count(header) == 1  # the first chunk already has it
    assert all(c.text.startswith(header) for c in chunks[1:])
    plain = chunk_document(doc(TABLE), max_words=22, overlap_words=0, min_words=5)
    assert [c.id for c in chunks] == [c.id for c in plain]
    assert not plain[1].text.startswith(header)  # off by default


def test_a_header_is_not_carried_past_prose_or_into_prose() -> None:
    text = (
        TABLE
        + "The company "
        + "reports every figure in this section in full detail " * 3
        + "\nMore prose here.\n"
    )
    chunks = chunk_document(
        doc(text), max_words=22, overlap_words=0, min_words=5, carry_headers=True
    )
    assert not chunks[-1].text.startswith("(in millions)")


UNIT_DOC = (
    "Consolidated Balance Sheets\n"
    "(in millions, except per share data)\n"
    "Cash | 1,000 | 900\nReceivables | 2,000 | 1,800\nInventory | 3,000 | 2,700\n"
    "Payables | 4,000 | 3,600\n"
    "Accruals | 5,000 | 4,500\nDebt | 6,000 | 5,400\nEquity | 7,000 | 6,300\n"
)


def test_a_table_chunk_without_a_unit_gets_the_unit_stated_above() -> None:
    chunks = chunk_document(
        doc(UNIT_DOC), max_words=22, overlap_words=0, min_words=5, carry_units=True
    )
    assert len(chunks) > 1
    assert "(in millions" in chunks[0].text and "Unit stated earlier" not in chunks[0].text
    unit = "Unit stated earlier in this filing: (in millions, except per share data)"
    assert chunks[1].text.startswith(unit)
    assert "Unit stated" not in chunks[-1].text  # one row: too little to be a table
    plain = chunk_document(doc(UNIT_DOC), max_words=22, overlap_words=0, min_words=5)
    assert [c.id for c in plain] == [c.id for c in chunks]
    assert all("Unit stated" not in c.text for c in plain)


def test_prose_and_tiny_tables_do_not_get_a_unit() -> None:
    text = "(in millions)\n" + "Revenue grew because customers bought more of our products. " * 3
    text += "\nWe had 164,000 employees at year end.\nShort | 1 | 2\n"
    chunks = chunk_document(doc(text), max_words=30, overlap_words=0, min_words=5, carry_units=True)
    assert not any("Unit stated" in c.text for c in chunks)


def test_a_share_or_barrel_unit_does_not_replace_the_dollar_unit() -> None:
    rows = "".join(f"Row {n} | {n},000 | {n},500\n" for n in range(1, 13))
    text = "(in millions)\n" + rows + "(Shares in millions)\n" + rows
    chunks = chunk_document(doc(text), max_words=25, overlap_words=0, min_words=5, carry_units=True)
    carried = [c.text.splitlines()[0] for c in chunks if c.text.startswith("Unit stated")]
    assert carried and all(line.endswith("(in millions)") for line in carried)

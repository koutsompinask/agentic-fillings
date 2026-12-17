from rag.chunking import Document, chunk_document, is_heading, load_documents
from rag.config import DEFAULT_DATASET_DIR
from tests.markers import TENDER_DIR, requires_dataset, requires_tender_pack


def doc(text: str) -> Document:
    return Document(id="d", code="D", title="Doc", text=text)


def test_heading_detection() -> None:
    assert is_heading("Key Dates")
    assert not is_heading("Issue Date | 10th December 2026")  # table row
    assert not is_heading("Tenderers should note that:")  # lead-in sentence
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


@requires_tender_pack
def test_tender_pack_loads() -> None:
    docs = {d.code: d for d in load_documents(TENDER_DIR)}
    assert set(docs) == {"RFT", "TRD", "APP_A", "APP_C", "APP_D"}
    assert all(d.text.strip() for d in docs.values())  # preprocessing delivers clean text
    assert "15th January 2027" in docs["RFT"].text


def test_heading_detector_rejects_sentences_and_urls() -> None:
    assert not is_heading(
        "Further information is available at our corporate website www.donegalcoco.ie"
    )
    assert is_heading("Use of eTenders")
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

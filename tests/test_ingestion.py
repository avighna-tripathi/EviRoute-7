from pathlib import Path

import pymupdf
import pytest
from docx import Document as DocxDocument

from eviroute.ingestion import ingest_document


def test_txt_chunks_are_stable_and_traceable(tmp_path: Path) -> None:
    source = tmp_path / "notes.txt"
    source.write_text("Alpha beta gamma delta epsilon zeta.", encoding="utf-8")
    first = ingest_document(source, chunk_size_tokens=3, chunk_overlap_tokens=1)
    second = ingest_document(source, chunk_size_tokens=3, chunk_overlap_tokens=1)

    assert first == second
    assert len(first.chunks) > 1
    assert first.document.chunks == [chunk.chunk_id for chunk in first.chunks]
    assert all(first.text[chunk.start_offset:chunk.end_offset] == chunk.text for chunk in first.chunks)
    assert all(chunk.page_number is None for chunk in first.chunks)
    assert "gamma" in first.chunks[0].text and "gamma" in first.chunks[1].text


def test_pdf_chunks_retain_page_boundaries_and_offsets(tmp_path: Path) -> None:
    source = tmp_path / "two-pages.pdf"
    with pymupdf.open() as pdf:
        for line in ("First page evidence", "Second page finding"):
            page = pdf.new_page()
            page.insert_text((72, 72), line)
        pdf.save(source)

    result = ingest_document(source, chunk_size_tokens=20, chunk_overlap_tokens=0)
    assert [chunk.page_number for chunk in result.chunks] == [1, 2]
    assert result.chunks[0].text == "First page evidence"
    assert result.chunks[1].text == "Second page finding"
    assert all(result.text[chunk.start_offset:chunk.end_offset] == chunk.text for chunk in result.chunks)


def test_docx_keeps_paragraph_and_table_order(tmp_path: Path) -> None:
    source = tmp_path / "research.docx"
    doc = DocxDocument()
    doc.add_paragraph("Before table")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Value"
    doc.add_paragraph("After table")
    doc.save(source)

    result = ingest_document(source, chunk_size_tokens=100, chunk_overlap_tokens=0)
    assert result.text.index("Before table") < result.text.index("Metric\tValue") < result.text.index("After table")
    assert result.chunks[0].page_number is None
    assert result.text[result.chunks[0].start_offset:result.chunks[0].end_offset] == result.chunks[0].text


def test_empty_or_invalid_inputs_fail_clearly(tmp_path: Path) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_text(" \n ", encoding="utf-8")
    with pytest.raises(ValueError, match="no extractable text"):
        ingest_document(empty)
    with pytest.raises(ValueError, match="overlap"):
        ingest_document(empty, chunk_size_tokens=2, chunk_overlap_tokens=2)
    other = tmp_path / "file.bin"
    other.write_bytes(b"abc")
    with pytest.raises(ValueError, match="Unsupported"):
        ingest_document(other)

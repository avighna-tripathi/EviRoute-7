"""CPU-friendly document extraction with stable source and page provenance."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from eviroute.schemas import Document, EvidenceChunk, SourceType


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class SpanTokenizer(Protocol):
    """Return ordered, nonempty, half-open character spans for model tokens."""

    def spans(self, text: str) -> list[tuple[int, int]]: ...


class RegexTokenizer:
    """Lightweight local token proxy; GPU runs can inject model token offsets."""

    def spans(self, text: str) -> list[tuple[int, int]]:
        return [(match.start(), match.end()) for match in TOKEN_PATTERN.finditer(text)]


@dataclass(frozen=True)
class SourceSegment:
    text: str
    page_number: int | None
    start_offset: int


@dataclass(frozen=True)
class IngestedDocument:
    document: Document
    text: str
    chunks: tuple[EvidenceChunk, ...]


def _extract_pdf(raw: bytes) -> list[tuple[str, int | None]]:
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError("PDF extraction requires the ingestion extra") from exc

    try:
        with pymupdf.open(stream=raw, filetype="pdf") as pdf:
            return [(page.get_text("text", sort=True).strip(), number)
                    for number, page in enumerate(pdf, start=1)]
    except Exception as exc:
        raise ValueError("Could not extract PDF text") from exc


def _extract_docx(raw: bytes) -> list[tuple[str, int | None]]:
    try:
        from docx import Document as DocxDocument
        from docx.table import Table
    except ImportError as exc:
        raise RuntimeError("DOCX extraction requires the ingestion extra") from exc

    from io import BytesIO

    try:
        docx = DocxDocument(BytesIO(raw))
        blocks: list[str] = []
        for item in docx.iter_inner_content():
            if isinstance(item, Table):
                for row in item.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    if any(cells):
                        blocks.append("\t".join(cells))
            elif item.text.strip():
                blocks.append(item.text.strip())
        return [("\n\n".join(blocks), None)]
    except Exception as exc:
        raise ValueError("Could not extract DOCX text") from exc


def _extract_txt(raw: bytes) -> list[tuple[str, int | None]]:
    try:
        return [(raw.decode("utf-8-sig").strip(), None)]
    except UnicodeDecodeError as exc:
        raise ValueError("TXT input must be UTF-8 encoded") from exc


def _assemble(segments: list[tuple[str, int | None]]) -> tuple[str, list[SourceSegment]]:
    parts: list[str] = []
    indexed: list[SourceSegment] = []
    offset = 0
    for text, page_number in segments:
        if not text:
            continue
        if parts:
            parts.append("\n\n")
            offset += 2
        indexed.append(SourceSegment(text=text, page_number=page_number, start_offset=offset))
        parts.append(text)
        offset += len(text)
    return "".join(parts), indexed


def _chunk_segments(
    document_id: str,
    segments: list[SourceSegment],
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
    tokenizer: SpanTokenizer,
) -> tuple[EvidenceChunk, ...]:
    if chunk_size_tokens < 1 or not 0 <= chunk_overlap_tokens < chunk_size_tokens:
        raise ValueError("chunk size must be positive and overlap must be smaller than chunk size")
    chunks: list[EvidenceChunk] = []
    step = chunk_size_tokens - chunk_overlap_tokens
    for segment in segments:
        spans = tokenizer.spans(segment.text)
        previous_end = 0
        for start, end in spans:
            if start < previous_end or end <= start or end > len(segment.text):
                raise ValueError("tokenizer returned invalid or unordered offsets")
            previous_end = end
        for first in range(0, len(spans), step):
            window = spans[first:first + chunk_size_tokens]
            if not window:
                break
            start, end = window[0][0], window[-1][1]
            chunks.append(EvidenceChunk(
                chunk_id=f"{document_id}-chunk-{len(chunks) + 1:05d}",
                document_id=document_id,
                page_number=segment.page_number,
                start_offset=segment.start_offset + start,
                end_offset=segment.start_offset + end,
                text=segment.text[start:end],
            ))
            if first + chunk_size_tokens >= len(spans):
                break
    return tuple(chunks)


def ingest_document(
    path: str | Path,
    *,
    chunk_size_tokens: int = 512,
    chunk_overlap_tokens: int = 64,
    tokenizer: SpanTokenizer | None = None,
) -> IngestedDocument:
    """Extract, chunk and identify a document without model inference.

    Offsets refer to the returned assembled text; they do not refer to PDF bytes.
    PDF chunks stay within a single page. Files with no extractable text fail
    clearly so OCR can be handled as a separate future stage.
    """

    if chunk_size_tokens < 1 or not 0 <= chunk_overlap_tokens < chunk_size_tokens:
        raise ValueError("chunk size must be positive and overlap must be smaller than chunk size")
    source = Path(path)
    suffix = source.suffix.lower().lstrip(".")
    if suffix not in {item.value for item in SourceType}:
        raise ValueError(f"Unsupported document type: {source.suffix or '<none>'}")
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    document_id = f"doc-{hashlib.sha256(source.name.encode('utf-8') + raw).hexdigest()[:16]}"
    extractors = {"pdf": _extract_pdf, "docx": _extract_docx, "txt": _extract_txt}
    text, segments = _assemble(extractors[suffix](raw))
    if not text:
        raise ValueError("Document has no extractable text; OCR is not yet available")
    chunks = _chunk_segments(document_id, segments, chunk_size_tokens,
                             chunk_overlap_tokens, tokenizer or RegexTokenizer())
    if not chunks:
        raise ValueError("Document has no tokenizable text")
    document = Document(
        document_id=document_id,
        source_name=source.name,
        source_type=SourceType(suffix),
        metadata={"sha256": digest, "character_count": len(text)},
        chunks=[chunk.chunk_id for chunk in chunks],
    )
    return IngestedDocument(document=document, text=text, chunks=chunks)

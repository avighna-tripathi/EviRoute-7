# Document ingestion and chunking

`ingest_document(path, chunk_size_tokens=512, chunk_overlap_tokens=64)` accepts PDF, DOCX and UTF-8 TXT files. It returns an `IngestedDocument` with a validated `Document`, the assembled extracted text, and ordered `EvidenceChunk` records.

```python
from eviroute.ingestion import ingest_document

result = ingest_document("paper.pdf")
for chunk in result.chunks:
    assert result.text[chunk.start_offset:chunk.end_offset] == chunk.text
    print(chunk.chunk_id, chunk.page_number)
```

PDF extraction keeps chunks within page boundaries and uses 1-based page numbers. DOCX extraction retains paragraph and table order, flattening each table row into tab-separated cells. DOCX and TXT chunks use `page_number=None` because those formats do not provide stable page numbers at this stage. Offsets refer to characters in `result.text`, start at zero and exclude the end character. The source filename and file bytes determine a stable document ID; chunk IDs follow its source order. The full file SHA-256 is stored in document metadata.

The default regex tokenizer is a light local proxy that counts words and punctuation. It is **not** the exact token count of a language model. Kaggle model inference can pass an implementation of `SpanTokenizer` that returns offsets from the chosen model tokenizer; chunk size and overlap then use that model's tokenization. The tokenizer must return ordered, nonempty offsets within each source segment.

Scanned PDFs with no extractable text fail with a clear error. OCR and structured PDF table extraction are later extensions. For now PDF text, including text inside accessible tables, is captured in reading order where the PDF extractor can recover it.

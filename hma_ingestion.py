"""Data ingestion and embedding pipeline for HMA-Net.

This module provides a document processing function that:
1. Splits input text into approximately 4,000-token chunks.
2. Generates dense embeddings for each chunk with BGE-M3.
3. Returns a structured list suitable for downstream routing.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


TOKEN_TO_CHAR_RATIO = 4
CHUNK_SIZE_TOKENS = 4000
CHUNK_SIZE_CHARS = CHUNK_SIZE_TOKENS * TOKEN_TO_CHAR_RATIO
DEFAULT_BATCH_SIZE = 32
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"


@lru_cache(maxsize=1)
def _get_embedding_model() -> SentenceTransformer:
    """Load and cache the sentence-transformers embedding model."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def _build_text_splitter() -> RecursiveCharacterTextSplitter:
    """Create a splitter tuned for approximately 4,000-token slices."""
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE_CHARS,
        chunk_overlap=0,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
        keep_separator=False,
    )


def process_document(text: str) -> list[dict[str, Any]]:
    """Split a large document and embed its chunks.

    Args:
        text: Raw document text.

    Returns:
        A list of dictionaries in the form:
        [{"chunk_id": int, "text": str, "embedding": np.ndarray}]
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    stripped_text = text.strip()
    if not stripped_text:
        return []

    splitter = _build_text_splitter()
    chunks = splitter.split_text(stripped_text)
    if not chunks:
        return []

    model = _get_embedding_model()

    embeddings = model.encode(
        chunks,
        batch_size=DEFAULT_BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    return [
        {
            "chunk_id": chunk_id,
            "text": chunk_text,
            "embedding": embeddings[chunk_id],
        }
        for chunk_id, chunk_text in enumerate(chunks)
    ]


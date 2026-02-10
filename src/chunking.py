from __future__ import annotations

import re
from typing import List

from .models import Document


def _split_by_length(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end <= start:
            break
        chunk = text[start:end]
        chunks.append(chunk.strip())
        next_start = end - chunk_overlap
        if next_start <= start:
            next_start = end
        if next_start < 0:
            next_start = 0
        start = next_start
        if start >= text_len:
            break
    return [c for c in chunks if c]


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    text = text.strip()
    if chunk_size <= 0:
        return [text] if text else []
    if chunk_overlap < 0:
        chunk_overlap = 0
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 2)
    if len(text) <= chunk_size:
        return [text]

    paragraphs = re.split(r"\n\s*\n", text)
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = ""
        if len(para) <= chunk_size:
            current = para
            continue
        sentences = re.split(r"(?<=[.!?])\s+", para)
        buffer = ""
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            candidate = f"{buffer} {sentence}".strip() if buffer else sentence
            if len(candidate) <= chunk_size:
                buffer = candidate
                continue
            if buffer:
                chunks.append(buffer)
            if len(sentence) <= chunk_size:
                buffer = sentence
            else:
                chunks.extend(_split_by_length(sentence, chunk_size, chunk_overlap))
                buffer = ""
        if buffer:
            chunks.append(buffer)

    if current:
        chunks.append(current)

    final_chunks: List[str] = []
    for chunk in chunks:
        final_chunks.extend(_split_by_length(chunk, chunk_size, chunk_overlap))

    return [c.strip() for c in final_chunks if c.strip()]


def chunk_documents(docs: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    chunks: List[Document] = []
    for doc in docs:
        for idx, chunk in enumerate(split_text(doc.text, chunk_size, chunk_overlap), start=1):
            metadata = dict(doc.metadata)
            metadata["chunk"] = idx
            chunks.append(Document(text=chunk, metadata=metadata))
    return chunks

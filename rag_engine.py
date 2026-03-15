"""
RAG Engine — document loading, chunking, embedding, retrieval, and generation.
All embeddings via sentence-transformers (local). LLM via Ollama HTTP API.
"""

from __future__ import annotations

import io
import logging
import textwrap
from typing import Optional

import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 50
TOP_K: int = 3
OLLAMA_URL: str = "http://localhost:11434/api/generate"
OLLAMA_MODEL: str = "mistral"
EMBED_MODEL: str = "all-MiniLM-L6-v2"

# ---------------------------------------------------------------------------
# Lazy-loaded singleton embedder
# ---------------------------------------------------------------------------
_embedder: Optional[SentenceTransformer] = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


# ---------------------------------------------------------------------------
# Document loading
# ---------------------------------------------------------------------------


def load_pdf(file_bytes: bytes) -> str:
    """Extract plain text from a PDF byte buffer."""
    try:
        import PyPDF2  # local import keeps top-level imports clean

        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        pages: list[str] = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
        return "\n\n".join(pages)
    except Exception as exc:
        logger.error("PDF extraction failed: %s", exc)
        raise ValueError(f"Could not read PDF: {exc}") from exc


def load_docx(file_bytes: bytes) -> str:
    """Extract plain text from a DOCX byte buffer."""
    try:
        from docx import Document  # python-docx

        doc = Document(io.BytesIO(file_bytes))
        paragraphs: list[str] = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)
    except Exception as exc:
        logger.error("DOCX extraction failed: %s", exc)
        raise ValueError(f"Could not read DOCX: {exc}") from exc


def load_txt(file_bytes: bytes) -> str:
    """Decode a plain-text byte buffer."""
    try:
        return file_bytes.decode("utf-8", errors="replace")
    except Exception as exc:
        logger.error("TXT decode failed: %s", exc)
        raise ValueError(f"Could not read TXT: {exc}") from exc


def load_document(file_bytes: bytes, filename: str) -> str:
    """Dispatch to the correct loader based on file extension."""
    ext = filename.lower().rsplit(".", 1)[-1]
    loaders = {"pdf": load_pdf, "docx": load_docx, "txt": load_txt}
    if ext not in loaders:
        raise ValueError(f"Unsupported file type: .{ext}")
    return loaders[ext](file_bytes)


# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------


def chunk_text(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """
    Split *text* into overlapping fixed-size chunks.

    Strategy:
    1. Split on double-newlines (paragraph boundaries) first.
    2. If a paragraph is still larger than *chunk_size*, split it on
       single-newlines, then on whitespace.
    3. Accumulate words into chunks of at most *chunk_size* characters
       with *overlap* characters of trailing context carried forward.
    """
    if not text or not text.strip():
        return []

    # Flatten into a single token stream (words)
    words: list[str] = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start: int = 0

    while start < len(words):
        # Build a chunk up to chunk_size characters
        end = start
        length = 0
        while end < len(words) and length + len(words[end]) + 1 <= chunk_size:
            length += len(words[end]) + 1
            end += 1

        # Ensure at least one word is always consumed
        if end == start:
            end = start + 1

        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        # Advance start, keeping *overlap* characters of context
        overlap_words: list[str] = []
        overlap_len = 0
        for word in reversed(words[start:end]):
            if overlap_len + len(word) + 1 > overlap:
                break
            overlap_words.insert(0, word)
            overlap_len += len(word) + 1

        # Move forward by however many words were NOT in the overlap.
        # If the entire chunk fits within the overlap window we must still
        # advance by at least 1 word to avoid an infinite loop, and we
        # skip producing a redundant trailing chunk.
        non_overlap = (end - start) - len(overlap_words)
        advance = max(non_overlap, 1)
        start += advance
        # If the remaining words are all already covered by the last chunk,
        # stop to avoid a tiny trailing duplicate.
        if start >= len(words) or end >= len(words):
            break

    return [c for c in chunks if c.strip()]


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------


class VectorStore:
    """In-memory FAISS index paired with the original text chunks."""

    def __init__(self) -> None:
        self.chunks: list[str] = []
        self.index: Optional[faiss.IndexFlatL2] = None
        self._dim: int = 0

    def build(self, chunks: list[str]) -> None:
        """Embed *chunks* and build a flat L2 FAISS index."""
        if not chunks:
            raise ValueError("Cannot build vector store from empty chunk list.")

        embedder = get_embedder()
        embeddings: np.ndarray = embedder.encode(chunks, show_progress_bar=False)
        embeddings = np.array(embeddings, dtype=np.float32)

        self._dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(self._dim)
        self.index.add(embeddings)
        self.chunks = list(chunks)
        logger.info("VectorStore built: %d chunks, dim=%d", len(chunks), self._dim)

    def search(self, query: str, top_k: int = TOP_K) -> list[tuple[str, float]]:
        """Return up to *top_k* (chunk, distance) pairs for *query*."""
        if self.index is None or not self.chunks:
            raise RuntimeError("VectorStore is empty — call build() first.")

        embedder = get_embedder()
        q_vec: np.ndarray = embedder.encode([query], show_progress_bar=False)
        q_vec = np.array(q_vec, dtype=np.float32)

        k = min(top_k, len(self.chunks))
        distances, indices = self.index.search(q_vec, k)

        results: list[tuple[str, float]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            results.append((self.chunks[idx], float(dist)))
        return results

    @property
    def is_ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0


# ---------------------------------------------------------------------------
# Ollama integration
# ---------------------------------------------------------------------------


def query_ollama(prompt: str, model: str = OLLAMA_MODEL, timeout: int = 120) -> str:
    """
    Send *prompt* to the local Ollama server and return the generated text.
    Uses stream=False for a single JSON response.
    """
    payload = {"model": model, "prompt": prompt, "stream": False}
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        return data.get("response", "").strip()
    except requests.ConnectionError as exc:
        raise RuntimeError(
            "Cannot connect to Ollama. Make sure `ollama serve` is running on localhost:11434."
        ) from exc
    except requests.Timeout as exc:
        raise RuntimeError(
            "Ollama request timed out after %d seconds." % timeout
        ) from exc
    except requests.HTTPError as exc:
        raise RuntimeError(f"Ollama returned HTTP error: {exc}") from exc


# ---------------------------------------------------------------------------
# RAG pipeline
# ---------------------------------------------------------------------------


def build_prompt(question: str, context_chunks: list[str]) -> str:
    """Format retrieved chunks and the user question into a single prompt."""
    context_block = "\n\n---\n\n".join(
        f"[Source {i + 1}]\n{chunk}" for i, chunk in enumerate(context_chunks)
    )
    prompt = textwrap.dedent(f"""\
        You are a helpful assistant. Use ONLY the context below to answer the question.
        If the answer is not in the context, say "I don't have enough information to answer that."

        CONTEXT:
        {context_block}

        QUESTION: {question}

        ANSWER:""")
    return prompt


def answer_question(
    question: str,
    vector_store: VectorStore,
    top_k: int = TOP_K,
) -> tuple[str, list[str]]:
    """
    Full RAG pipeline:
    1. Retrieve top-k chunks.
    2. Build prompt.
    3. Call Ollama.
    4. Return (answer, source_chunks).
    """
    if not vector_store.is_ready:
        raise RuntimeError("No document loaded. Please upload a document first.")
    if not question or not question.strip():
        raise ValueError("Question must not be empty.")

    results = vector_store.search(question, top_k=top_k)
    source_chunks = [chunk for chunk, _ in results]

    prompt = build_prompt(question, source_chunks)
    answer = query_ollama(prompt)
    return answer, source_chunks

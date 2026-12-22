"""Dense embedder, BM25 sparse encoder and cross-encoder reranker."""

import logging
import threading
from collections import Counter
from pathlib import Path
from typing import Protocol
from zlib import crc32

from vnrag.config import Settings
from vnrag.text import clean_text, tokenize

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]:
        """Relevance of each text to the query, in [0, 1]."""
        ...


class Bm25Encoder:
    """Client-side half of BM25: term-frequency saturation and length normalisation.

    Qdrant supplies the IDF half at query time (`Modifier.IDF`), so scores stay correct as
    documents are added without re-encoding anything. `avg_len` is a constant for the same reason.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75, avg_len: float = 300.0) -> None:
        self.k1, self.b, self.avg_len = k1, b, avg_len

    @staticmethod
    def _index(token: str) -> int:
        return crc32(token.encode("utf-8"))

    def encode_document(self, text: str) -> dict[int, float]:
        tokens = tokenize(text)
        norm = self.k1 * (1 - self.b + self.b * len(tokens) / self.avg_len)
        weights: dict[int, float] = {}
        for token, tf in Counter(tokens).items():
            index = self._index(token)
            weights[index] = weights.get(index, 0.0) + tf * (self.k1 + 1) / (tf + norm)
        return weights

    def encode_query(self, text: str) -> dict[int, float]:
        return {self._index(token): 1.0 for token in tokenize(text)}


def resolve_dtype(requested: str) -> str:
    """bfloat16 is several times faster, but only on CPUs with native support for it."""
    if requested != "auto":
        return requested
    try:
        flags = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except OSError:
        return "float32"
    return "bfloat16" if "amx_bf16" in flags or "avx512_bf16" in flags else "float32"


class SentenceTransformerEmbedder:
    def __init__(self, settings: Settings) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        dtype = resolve_dtype(settings.model_dtype)
        logger.info("loading %s (%s)", settings.embedding_model, dtype)
        self._model = SentenceTransformer(
            settings.embedding_model, model_kwargs={"dtype": getattr(torch, dtype)}
        )
        self._model.max_seq_length = settings.max_seq_length
        self._lock = threading.Lock()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            vectors = self._model.encode(texts, batch_size=8, normalize_embeddings=True)
        return [[float(x) for x in vector] for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([clean_text(text)])[0]


class CrossEncoderReranker:
    def __init__(self, settings: Settings) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        dtype = resolve_dtype(settings.model_dtype)
        logger.info("loading %s (%s)", settings.reranker_model, dtype)
        self._model = CrossEncoder(
            settings.reranker_model,
            max_length=settings.max_seq_length,
            model_kwargs={"dtype": getattr(torch, dtype)},
        )
        self._lock = threading.Lock()

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        pairs = [(clean_text(query), text) for text in texts]
        with self._lock:
            # A single-label cross-encoder applies a sigmoid by default, hence [0, 1].
            scores = self._model.predict(pairs, batch_size=8)
        return [float(score) for score in scores]

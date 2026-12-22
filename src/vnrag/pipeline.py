"""End-to-end service used by the API, the CLI and the evaluation."""

import logging
import time
from pathlib import Path

from pydantic import BaseModel
from qdrant_client import QdrantClient

from vnrag.config import Settings
from vnrag.generation import REFUSAL, Citation, generate_answer
from vnrag.ingest.chunker import chunk_blocks
from vnrag.ingest.loaders import load_document
from vnrag.llm.clients import LLMClient, build_llm
from vnrag.models import RetrievalMode, RetrievalResult, ScoredChunk
from vnrag.retrieval.encoders import (
    Bm25Encoder,
    CrossEncoderReranker,
    Embedder,
    SentenceTransformerEmbedder,
)
from vnrag.retrieval.retriever import Retriever
from vnrag.retrieval.store import ChunkStore
from vnrag.text import clean_text

logger = logging.getLogger(__name__)


class Latency(BaseModel):
    search_ms: float
    rerank_ms: float
    generate_ms: float
    total_ms: float


class AskResult(BaseModel):
    question: str
    answer: str
    refused: bool
    refusal_reason: str | None = None
    citations: list[Citation]
    retrieved_chunks: list[ScoredChunk]
    mode: RetrievalMode
    confidence: float
    latency: Latency


class IngestResult(BaseModel):
    file: str
    title: str
    chunks: int
    seconds: float


class RagPipeline:
    def __init__(
        self,
        settings: Settings,
        store: ChunkStore,
        embedder: Embedder,
        retriever: Retriever,
        llm: LLMClient,
        bm25: Bm25Encoder,
    ) -> None:
        self.settings, self.store, self.llm = settings, store, llm
        self._embedder, self._retriever, self._bm25 = embedder, retriever, bm25

    def ingest(
        self, path: Path, *, file: str | None = None, title: str | None = None
    ) -> IngestResult:
        started = time.perf_counter()
        file = clean_text(file or path.name)
        title = title or Path(file).stem
        chunks = chunk_blocks(
            load_document(path),
            file=file,
            title=title,
            max_words=self.settings.chunk_words,
            overlap_words=self.settings.chunk_overlap_words,
        )
        texts = [chunk.embedding_text for chunk in chunks]
        self.store.ensure_collection()
        self.store.replace_file(
            file,
            chunks,
            self._embedder.embed_documents(texts),
            [self._bm25.encode_document(text) for text in texts],
        )
        seconds = time.perf_counter() - started
        logger.info("ingested %s: %d chunks in %.1fs", file, len(chunks), seconds)
        return IngestResult(file=file, title=title, chunks=len(chunks), seconds=seconds)

    def retrieve(
        self, question: str, mode: RetrievalMode | None = None, top_k: int | None = None
    ) -> RetrievalResult:
        return self._retriever.retrieve(
            clean_text(question),
            mode or self.settings.retrieval_mode,
            top_k or self.settings.top_k,
        )

    def is_weak(self, result: RetrievalResult) -> bool:
        threshold = (
            self.settings.min_rerank_score
            if result.mode is RetrievalMode.HYBRID_RERANK
            else self.settings.min_dense_score
        )
        return not result.chunks or result.confidence < threshold

    def ask(
        self, question: str, mode: RetrievalMode | None = None, top_k: int | None = None
    ) -> AskResult:
        started = time.perf_counter()
        question = clean_text(question)
        retrieval = self.retrieve(question, mode, top_k)
        answer, citations, reason = REFUSAL, list[Citation](), None
        generation_started = time.perf_counter()
        if self.is_weak(retrieval):
            reason = "weak_retrieval"
        else:
            generated = generate_answer(self.llm, question, retrieval.chunks)
            answer, citations = generated.answer, generated.citations
            reason = "no_supported_answer" if generated.refused else None
        finished = time.perf_counter()
        return AskResult(
            question=question,
            answer=answer,
            refused=reason is not None,
            refusal_reason=reason,
            citations=citations,
            retrieved_chunks=retrieval.chunks,
            mode=retrieval.mode,
            confidence=retrieval.confidence,
            latency=Latency(
                search_ms=retrieval.search_ms,
                rerank_ms=retrieval.rerank_ms,
                generate_ms=(finished - generation_started) * 1000,
                total_ms=(finished - started) * 1000,
            ),
        )


def build_pipeline(settings: Settings) -> RagPipeline:
    """Wire the real models and services together."""
    client = QdrantClient(
        url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=30
    )
    store = ChunkStore(client, settings.qdrant_collection, settings.embedding_dim)
    embedder, bm25 = SentenceTransformerEmbedder(settings), Bm25Encoder()
    retriever = Retriever(store, embedder, bm25, CrossEncoderReranker(settings), settings)
    return RagPipeline(settings, store, embedder, retriever, build_llm(settings), bm25)

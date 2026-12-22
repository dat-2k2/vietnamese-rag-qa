"""Dense, hybrid and hybrid + rerank retrieval."""

import time
from collections.abc import Sequence

from vnrag.config import Settings
from vnrag.models import Chunk, RetrievalMode, RetrievalResult, ScoredChunk
from vnrag.retrieval.encoders import Bm25Encoder, Embedder, Reranker
from vnrag.retrieval.store import ChunkStore


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> dict[str, float]:
    """Merge rankings by rank alone, since cosine and BM25 scores are not comparable."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return dict(sorted(scores.items(), key=lambda pair: (-pair[1], pair[0])))


class Retriever:
    def __init__(
        self,
        store: ChunkStore,
        embedder: Embedder,
        bm25: Bm25Encoder,
        reranker: Reranker,
        settings: Settings,
    ) -> None:
        self._store, self._embedder, self._bm25 = store, embedder, bm25
        self._reranker, self._settings = reranker, settings

    def retrieve(self, question: str, mode: RetrievalMode, top_k: int) -> RetrievalResult:
        cfg = self._settings
        candidate_k = max(cfg.candidate_k, top_k)
        started = time.perf_counter()
        dense = self._store.search_dense(self._embedder.embed_query(question), candidate_k)
        cosine = {chunk.id: score for chunk, score in dense}
        chunks: dict[str, Chunk] = {chunk.id: chunk for chunk, _ in dense}
        scores = dict(cosine)
        if mode is not RetrievalMode.DENSE:
            sparse = self._store.search_sparse(self._bm25.encode_query(question), candidate_k)
            chunks |= {chunk.id: chunk for chunk, _ in sparse}
            scores = reciprocal_rank_fusion(
                [[chunk.id for chunk, _ in dense], [chunk.id for chunk, _ in sparse]], cfg.rrf_k
            )
        searched = time.perf_counter()

        ranked = [
            ScoredChunk(chunk=chunks[id_], score=score, dense_score=cosine.get(id_))
            for id_, score in list(scores.items())[:candidate_k]
        ]
        # RRF scores only encode rank, so without a reranker confidence is the best cosine.
        confidence = max(cosine.values(), default=0.0)
        if mode is RetrievalMode.HYBRID_RERANK and ranked:
            relevance = self._reranker.score(question, [c.chunk.embedding_text for c in ranked])
            for item, score in zip(ranked, relevance, strict=True):
                item.score = score
            ranked.sort(key=lambda item: item.score, reverse=True)
            confidence = ranked[0].score
        return RetrievalResult(
            mode=mode,
            chunks=ranked[:top_k],
            confidence=confidence,
            search_ms=(searched - started) * 1000,
            rerank_ms=(time.perf_counter() - searched) * 1000
            if mode is RetrievalMode.HYBRID_RERANK
            else 0.0,
        )

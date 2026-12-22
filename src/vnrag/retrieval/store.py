"""Qdrant storage: one point per chunk, with a dense and a BM25 sparse vector."""

from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from vnrag.models import Chunk

DENSE = "dense"
SPARSE = "bm25"
_UPSERT_BATCH = 64


class DocumentInfo(BaseModel):
    file: str
    title: str
    chunks: int


def _sparse(weights: dict[int, float]) -> qm.SparseVector:
    return qm.SparseVector(indices=list(weights), values=list(weights.values()))


class ChunkStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int) -> None:
        self._client, self._collection, self._dim = client, collection, dim

    def ensure_collection(self) -> None:
        if self._client.collection_exists(self._collection):
            return
        self._client.create_collection(
            self._collection,
            vectors_config={
                DENSE: qm.VectorParams(size=self._dim, distance=qm.Distance.COSINE),
            },
            sparse_vectors_config={SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
        )
        self._client.create_payload_index(
            self._collection, "file", field_schema=qm.PayloadSchemaType.KEYWORD
        )

    def replace_file(
        self,
        file: str,
        chunks: list[Chunk],
        dense: list[list[float]],
        sparse: list[dict[int, float]],
    ) -> None:
        """Index a file idempotently: write the new chunks, then drop stale ones."""
        points = [
            qm.PointStruct(
                id=chunk.id,
                vector={DENSE: vector, SPARSE: _sparse(weights)},
                payload=chunk.model_dump(),
            )
            for chunk, vector, weights in zip(chunks, dense, sparse, strict=True)
        ]
        for start in range(0, len(points), _UPSERT_BATCH):
            self._client.upsert(
                self._collection, points=points[start : start + _UPSERT_BATCH], wait=True
            )
        self._client.delete(
            self._collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(
                    must=[qm.FieldCondition(key="file", match=qm.MatchValue(value=file))],
                    must_not=[qm.HasIdCondition(has_id=[chunk.id for chunk in chunks])],
                )
            ),
            wait=True,
        )

    def search_dense(self, vector: list[float], limit: int) -> list[tuple[Chunk, float]]:
        return self._query(vector, DENSE, limit)

    def search_sparse(self, weights: dict[int, float], limit: int) -> list[tuple[Chunk, float]]:
        return self._query(_sparse(weights), SPARSE, limit) if weights else []

    def _query(
        self, query: list[float] | qm.SparseVector, using: str, limit: int
    ) -> list[tuple[Chunk, float]]:
        response = self._client.query_points(
            self._collection, query=query, using=using, limit=limit, with_payload=True
        )
        return [(Chunk.model_validate(point.payload), point.score) for point in response.points]

    def all_chunks(self) -> list[Chunk]:
        chunks: list[Chunk] = []
        offset = None
        while True:
            records, offset = self._client.scroll(
                self._collection, limit=256, offset=offset, with_payload=True
            )
            chunks.extend(Chunk.model_validate(record.payload) for record in records)
            if offset is None:
                return sorted(chunks, key=lambda chunk: (chunk.file, chunk.index))

    def documents(self) -> list[DocumentInfo]:
        infos: dict[str, DocumentInfo] = {}
        for chunk in self.all_chunks():
            info = infos.setdefault(
                chunk.file, DocumentInfo(file=chunk.file, title=chunk.title, chunks=0)
            )
            info.chunks += 1
        return list(infos.values())

    def count(self) -> int:
        return self._client.count(self._collection).count

"""Domain types shared by every layer."""

from enum import StrEnum

from pydantic import BaseModel, Field


class Block(BaseModel):
    """A paragraph produced by a loader, before chunking."""

    text: str
    page: int | None = None  # 1-based physical page; None for formats without pages
    section: str = ""


class Chunk(BaseModel):
    id: str
    file: str
    title: str
    section: str = ""
    page_start: int | None = None
    page_end: int | None = None
    index: int = Field(description="Position of the chunk inside its file")
    text: str

    @property
    def embedding_text(self) -> str:
        """Text that is indexed: the body prefixed with its document and section titles."""
        header = " — ".join(part for part in (self.title, self.section) if part)
        return f"{header}\n{self.text}" if header else self.text

    @property
    def locator(self) -> str:
        """Human-readable position: page(s) for PDF, section title for page-less formats."""
        if self.page_start is None:
            return f"mục “{self.section}”" if self.section else f"đoạn {self.index + 1}"
        if self.page_end is not None and self.page_end != self.page_start:
            return f"tr. {self.page_start}-{self.page_end}"
        return f"tr. {self.page_start}"

    @property
    def citation(self) -> str:
        return f"[{self.file}, {self.locator}]"


class RetrievalMode(StrEnum):
    DENSE = "dense"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float = Field(description="Score of the last ranking stage that ran")
    dense_score: float | None = Field(default=None, description="Cosine similarity, if retrieved")


class RetrievalResult(BaseModel):
    mode: RetrievalMode
    chunks: list[ScoredChunk]
    confidence: float = Field(description="Best rerank score, or best cosine without a reranker")
    search_ms: float
    rerank_ms: float

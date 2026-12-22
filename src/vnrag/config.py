"""Runtime configuration, read from environment variables or `.env`."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from vnrag.models import RetrievalMode


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Vector store
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "vnrag"

    # Models
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    model_dtype: Literal["auto", "float32", "bfloat16"] = "auto"
    max_seq_length: int = 512

    # Chunking, in whitespace-separated words (one Vietnamese syllable each)
    chunk_words: int = 220
    chunk_overlap_words: int = 40

    # Retrieval
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    candidate_k: int = 20
    top_k: int = 5
    rrf_k: int = 60

    # Refusal gates, calibrated by `eval/calibrate.py` on questions outside the eval set
    min_rerank_score: float = 0.305
    min_dense_score: float = 0.563

    # Generation
    llm_backend: Literal["ollama", "openai"] = "ollama"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "gemma3:4b"
    ollama_num_ctx: int = 8192
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    llm_timeout_s: float = 300.0
    llm_max_tokens: int = 512

    # API
    max_upload_mb: int = 30


@lru_cache
def get_settings() -> Settings:
    return Settings()

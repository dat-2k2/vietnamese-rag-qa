"""Fakes for every external service: models, LLM and the Qdrant server (in-memory client)."""

import pytest
from qdrant_client import QdrantClient

from vnrag.config import Settings
from vnrag.pipeline import RagPipeline
from vnrag.retrieval.encoders import Bm25Encoder
from vnrag.retrieval.retriever import Retriever
from vnrag.retrieval.store import ChunkStore
from vnrag.text import tokenize

TOPICS = ["phở", "luật", "vịnh", "lương"]


class FakeEmbedder:
    """One dimension per topic word, so similarity is predictable."""

    def embed_documents(self, texts):
        return [[float(topic in tokenize(text)) for topic in TOPICS] + [0.1] for text in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class FakeReranker:
    """Share of query syllables found in the text."""

    def score(self, query, texts):
        wanted = set(query.lower().split())
        return [len(wanted & set(text.lower().split())) / len(wanted) for text in texts]


class FakeLLM:
    name = "fake/llm"

    def __init__(self, *replies):
        self.replies = list(replies) or ["Trả lời [1]."]
        self.prompts = []
        self.ready = True

    def complete(self, system, user, *, json_mode=False):
        self.prompts.append(user)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]

    def is_ready(self):
        return self.ready


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def pipeline(llm):
    settings = Settings(_env_file=None, embedding_dim=5, min_rerank_score=0.3, min_dense_score=0.3)
    store = ChunkStore(QdrantClient(":memory:"), "test", settings.embedding_dim)
    store.ensure_collection()
    embedder, bm25 = FakeEmbedder(), Bm25Encoder()
    retriever = Retriever(store, embedder, bm25, FakeReranker(), settings)
    return RagPipeline(settings, store, embedder, retriever, llm, bm25)


@pytest.fixture
def html_file(tmp_path):
    path = tmp_path / "doc.html"
    path.write_text(
        "<h2>Món ăn</h2><p>Phở là món ăn truyền thống của Việt Nam.</p>"
        "<h2>Địa danh</h2><p>Vịnh Hạ Long là di sản thiên nhiên thế giới.</p>",
        encoding="utf-8",
    )
    return path

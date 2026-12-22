import pytest

from vnrag.models import RetrievalMode
from vnrag.retrieval.encoders import Bm25Encoder, resolve_dtype
from vnrag.retrieval.retriever import reciprocal_rank_fusion


def test_rrf_rewards_agreement_over_a_single_first_place():
    fused = reciprocal_rank_fusion([["a", "b"], ["c", "b"]], k=60)
    assert list(fused) == ["b", "a", "c"]
    assert fused["b"] == pytest.approx(2 / 62)
    assert fused["a"] == pytest.approx(1 / 61)


def test_rrf_of_nothing_is_empty():
    assert reciprocal_rank_fusion([[], []]) == {}


def test_bm25_saturates_term_frequency_and_penalises_length():
    encoder = Bm25Encoder()
    phở = encoder._index("phở")
    once, many = encoder.encode_document("phở")[phở], encoder.encode_document("phở " * 50)[phở]
    assert once < many < encoder.k1 + 1
    long_text = "phở " + " ".join(f"từ{i}" for i in range(500))
    assert encoder.encode_document(long_text)[phở] < once


def test_explicit_dtype_wins():
    assert resolve_dtype("float32") == "float32"


@pytest.mark.parametrize("mode", list(RetrievalMode))
def test_every_mode_finds_the_right_chunk(pipeline, html_file, mode):
    pipeline.ingest(html_file)
    result = pipeline.retrieve("Vịnh Hạ Long là gì", mode)
    assert result.chunks[0].chunk.section == "Địa danh"
    assert (result.rerank_ms > 0) == (mode is RetrievalMode.HYBRID_RERANK)


def test_bm25_reaches_chunks_the_dense_model_cannot_separate(pipeline, tmp_path):
    path = tmp_path / "a.html"
    path.write_text(
        "<h2>A</h2><p>Biểu mẫu X12.</p><h2>B</h2><p>Biểu mẫu Y34.</p>", encoding="utf-8"
    )
    pipeline.ingest(path)
    result = pipeline.retrieve("Y34", RetrievalMode.HYBRID)
    assert result.chunks[0].chunk.section == "B"


def test_reingesting_replaces_stale_chunks(pipeline, html_file):
    pipeline.ingest(html_file)
    pipeline.ingest(html_file)
    assert pipeline.store.count() == 2
    html_file.write_text("<h2>Món ăn</h2><p>Bún chả.</p>", encoding="utf-8")
    pipeline.ingest(html_file)
    assert [c.text for c in pipeline.store.all_chunks()] == ["Bún chả."]


def test_search_on_empty_store_returns_nothing(pipeline):
    result = pipeline.retrieve("phở")
    assert result.chunks == []
    assert pipeline.is_weak(result)

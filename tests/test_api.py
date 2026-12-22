import pytest
from fastapi.testclient import TestClient

from vnrag.api import create_app
from vnrag.generation import REFUSAL
from vnrag.llm.clients import LLMError


@pytest.fixture
def client(pipeline):
    with TestClient(create_app(pipeline)) as test_client:
        yield test_client


def upload(client, path, name=None):
    return client.post("/ingest", files={"file": (name or path.name, path.read_bytes())})


def test_ingest_then_ask_returns_the_full_contract(client, html_file):
    assert upload(client, html_file).json()["chunks"] == 2
    body = client.post("/ask", json={"question": "Phở là món ăn gì"}).json()
    assert body["answer"] == "Trả lời [doc.html, mục “Món ăn”]."
    assert body["citations"][0]["file"] == "doc.html"
    assert body["retrieved_chunks"][0]["chunk"]["section"] == "Món ăn"
    assert set(body["latency"]) == {"search_ms", "rerank_ms", "generate_ms", "total_ms"}


def test_weak_retrieval_refuses_without_calling_the_llm(client, html_file, llm):
    upload(client, html_file)
    body = client.post("/ask", json={"question": "giá vàng hôm nay"}).json()
    assert (body["answer"], body["refusal_reason"]) == (REFUSAL, "weak_retrieval")
    assert llm.prompts == []


def test_client_path_is_stripped_from_the_file_name(client, html_file):
    assert upload(client, html_file, "../../etc/a.html").json()["file"] == "a.html"


def test_unsupported_and_broken_files(client, tmp_path):
    path = tmp_path / "bad.pdf"
    path.write_bytes(b"nope")
    response = upload(client, path)
    assert response.status_code == 422
    assert response.json()["detail"].startswith("bad.pdf")
    assert upload(client, path, "a.exe").status_code == 415


def test_oversized_upload_is_rejected(client, pipeline, tmp_path):
    pipeline.settings.max_upload_mb = 1
    path = tmp_path / "big.html"
    path.write_bytes(b"x" * (1024 * 1024 + 1))
    assert upload(client, path).status_code == 413


@pytest.mark.parametrize(
    "body",
    [
        {"question": ""},
        {"question": "  "},
        {"question": "a", "mode": "x"},
        {"question": "a", "top_k": 99},
    ],
)
def test_invalid_questions_are_rejected(client, body):
    assert client.post("/ask", json=body).status_code == 422


def test_llm_failure_is_a_502(client, html_file, llm, monkeypatch):
    upload(client, html_file)

    def fail(*_, **__):
        raise LLMError("LLM timed out")

    monkeypatch.setattr(llm, "complete", fail)
    response = client.post("/ask", json={"question": "Phở là món ăn gì"})
    assert (response.status_code, response.json()["detail"]) == (502, "LLM timed out")


def test_health_reports_components(client, llm):
    assert client.get("/health").json()["status"] == "ok"
    llm.ready = False
    response = client.get("/health")
    assert (response.status_code, response.json()["llm"]) == (503, False)


def test_documents_and_ui(client, html_file):
    upload(client, html_file)
    assert client.get("/documents").json() == [{"file": "doc.html", "title": "doc", "chunks": 2}]
    assert "Hỏi đáp tài liệu" in client.get("/").text

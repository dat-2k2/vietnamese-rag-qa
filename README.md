# vietnamese-rag-qa

Question answering over Vietnamese PDF, DOCX and HTML documents. Every answer cites its file and
page, and the system says "not found in the documents" when the evidence is weak. It runs locally
without an API key.

![The web UI answering a question about the Labour Code, with a page citation](docs/demo.png)

## Problem

Vietnamese legal and administrative documents are long, and people ask about them in everyday
words ("làm sếp thì thử việc mấy ngày?") that rarely match the official wording. A useful assistant
has to find the right article, answer only from it, show where the answer came from, and refuse
when the documents do not contain it.

Vietnamese adds problems of its own:

- **Unicode:** the same word can be stored composed or decomposed, and the two do not match. The
  DOCX in the demo corpus really does contain decomposed text.
- **Words:** spaces separate syllables, not words. "lao động" is one word.
- **PDF layout:** lines are hard-wrapped, and page headers interrupt the articles.

## Architecture

```mermaid
flowchart LR
  subgraph Ingestion
    F[PDF / DOCX / HTML] --> L[Loaders<br/>text, page, section]
    L --> N[NFC cleaning]
    N --> C[Section-aware chunks<br/>with overlap]
  end
  C --> E1[bge-m3<br/>dense vectors]
  C --> E2[BM25<br/>sparse vectors]
  E1 --> Q[(Qdrant)]
  E2 --> Q

  subgraph Answering
    U[Question] --> S[Dense search +<br/>BM25 search]
    S --> R[Reciprocal<br/>rank fusion]
    R --> X[bge-reranker-v2-m3]
    X --> G{Evidence<br/>strong enough?}
    G -- no --> NF[Not found in<br/>the documents]
    G -- yes --> M[LLM<br/>Ollama or OpenAI-compatible]
    M --> V[Citation check]
    V -- no valid citation --> NF
    V --> A["Answer with [file, page]"]
  end
  Q --- S
```

## Quick start

You need Docker with about 10 GB of free memory and 25 GB of disk. The first start downloads the
models.

```bash
docker compose up -d --build --wait
```

Download the demo corpus and index it:

```bash
docker compose exec api python scripts/download_corpus.py --api http://localhost:8000
```

Open <http://localhost:8000>, or call the API:

```bash
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "Thời gian thử việc tối đa của người quản lý doanh nghiệp là bao lâu?"}'
```

To use a hosted model, copy `.env.example` to `.env` and set `LLM_BACKEND=openai`,
`OPENAI_BASE_URL`, `OPENAI_API_KEY` and `OPENAI_MODEL`.

### API

| Endpoint | Purpose |
|---|---|
| `POST /ingest` | Multipart upload (`file`, optional `title`). Uploading the same file name replaces it. |
| `POST /ask` | `{"question", "mode"?, "top_k"?}` → answer, citations, retrieved chunks, latency per stage |
| `GET /documents` | Indexed files |
| `GET /health` | 200 when Qdrant and the LLM are ready, 503 otherwise |

Interactive API docs are at `/docs`.

## Evaluation

<!-- eval:start -->
40 answerable and 10 unanswerable questions over 653 chunks. Generator `ollama/gemma3:4b`, judge `ollama/qwen2.5:14b`, on CPU only (Intel(R) Xeon(R) Processor @ 2.10GHz, 4 vCPU), 2026-12-22.

| Metric | Dense only | Hybrid (dense + BM25, RRF) | Hybrid + rerank |
|---|---:|---:|---:|
| Recall@5 | 97.5% (39/40) | 97.5% (39/40) | 100.0% (40/40) |
| MRR@10 | 0.874 | 0.840 | 0.971 |
| Answer correctness (judge, mean of 0-2 scaled to 100%) | 78.8% | 81.2% | 77.5% |
| Fully correct answers (score 2) | 67.5% (27/40) | 70.0% (28/40) | 67.5% (27/40) |
| Citation accuracy (answers citing a gold passage) | 94.6% (35/37) | 89.5% (34/38) | 86.1% (31/36) |
| Citation precision (citations that are gold) | 67.3% (35/52) | 61.8% (34/55) | 55.4% (31/56) |
| Correct refusals (unanswerable) | 100.0% (10/10) | 100.0% (10/10) | 100.0% (10/10) |
| Wrong refusals (answerable) | 7.5% (3/40) | 5.0% (2/40) | 10.0% (4/40) |
| Retrieval latency p50 / p95 | 0.25 s / 0.30 s | 0.27 s / 0.31 s | 2.90 s / 4.44 s |
| End-to-end latency p50 / p95 | 23.2 s / 30.1 s | 24.1 s / 33.0 s | 27.3 s / 32.5 s |
<!-- eval:end -->

The table is written by [`eval/run_eval.py`](eval/run_eval.py), and a test fails if it differs from
the raw outputs saved in [`eval/runs/`](eval/runs). [`eval/results.md`](eval/results.md) lists every
question that was not fully correct.

**What the numbers say**

- **Reranking gives the best retrieval.** It is the only mode with a gold passage in the top 5 for
  every question, and it has the highest MRR.
- **BM25 did not help on this corpus.** Hybrid search without the reranker finds as many gold passages
  as dense search and ranks them slightly lower.
- **Better retrieval did not give better answers.** Correctness differs by one question between modes,
  which is noise at this size. The weak point is now the 4B generator: it sometimes refuses with the
  right passage in front of it, or uses the right passage and cites the number of another one.
- **Why the reranker is still the default:** its scores are the best signal for refusing. On the
  calibration set they let far fewer unanswerable questions through to the LLM than dense scores do
  (`uv run python eval/calibrate.py` prints both). If speed matters more, set `RETRIEVAL_MODE=dense`.
- **The judge is strict.** Every time it disagrees with the second scoring pass, it gives the lower
  score. The disagreements are listed in [`eval/results.md`](eval/results.md).

**How it is measured**

- **Gold passages** are stored as a file and an exact quote, not as chunk ids, so the eval set
  survives a change of chunk size. The runner stops if a quote is missing from the index.
- **Recall@5** is the share of questions with a gold passage in the top 5.
- **Answer correctness** is scored 0, 1 or 2 against a reference answer by a second model from a
  different family, using [`eval/rubric.md`](eval/rubric.md). A wrong refusal scores 0.
- **Citation accuracy** checks that an answer cites a passage that contains the evidence.
- **Refusal thresholds** come from a separate set, [`eval/calibration.jsonl`](eval/calibration.jsonl).

## Design decisions

| Decision | Why | Cost |
|---|---|---|
| Chunks never cross an article or section | A citation points to one article, and the section title is indexed with the text | Many short chunks |
| BM25 on syllables plus syllable pairs | Matches compounds such as "lao động" without a word segmenter | Larger sparse vectors |
| IDF computed by Qdrant, term weights by the client | New documents need no re-encoding | Average chunk length is a constant |
| Fusion by rank (RRF), not by score | Cosine and BM25 scores are not comparable | Ignores how confident each search is |
| The model cites `[1]`, and code turns it into `[file, page]` | A small model copies a digit reliably, and a citation can never name a file or page that does not exist | It can still pick the wrong passage |
| Two refusal gates: score threshold, then the model | The first is cheap and skips the LLM, the second catches near misses | Some answerable questions are refused |
| `gemma3:4b` as the default generator | Usable on a CPU, and its licence allows commercial use | Weaker than a hosted model |
| No LangChain or LlamaIndex | The pipeline is short, typed and easy to test | Connectors have to be written by hand |

DOCX and HTML files have no fixed pages, so those citations name the section instead.

## Development

Requires [uv](https://docs.astral.sh/uv/). Tests replace the models and the LLM with fakes and need
no network.

```bash
uv sync
```

```bash
uv run ruff check . && uv run mypy && uv run pytest
```

To reproduce the evaluation, start Qdrant and Ollama, pull both models, index the corpus and run
the script. It resumes if interrupted. The judge alone needs about 12 GB of free memory.

```bash
docker compose up -d qdrant ollama
```

```bash
docker compose exec ollama sh -c "ollama pull gemma3:4b && ollama pull qwen2.5:14b"
```

```bash
uv run python scripts/download_corpus.py && uv run vnrag ingest data/raw --manifest scripts/corpus_manifest.json
```

```bash
uv run python eval/run_eval.py --fresh
```

```
src/vnrag/     ingest/ (loaders, chunker), retrieval/ (encoders, store, retriever), llm/, generation, pipeline, api
scripts/       corpus download with pinned sources
eval/          questions, calibration set, rubric, judge check, runner, saved runs, results
tests/         unit and API tests, no external services
```

## Corpus

Documents are downloaded, never committed. Sources, checksums and licences are in
[`scripts/corpus_manifest.json`](scripts/corpus_manifest.json): the Labour Code 2019 and the
Personal Data Protection Law 2025 from the Official Gazette, a government leaflet on the Identity
Law 2023, and five Vietnamese Wikipedia articles (CC BY-SA 4.0) pinned by revision.

The Labour Code is the text as published in 2019, without later amendments. This is a demo and not
legal advice.

## Limitations

- **Small eval set.** With 40 answerable questions, one question moves a score by 2.5 points, so small
  gaps between modes mean little. Answers can also change slightly between identical runs.
- **Written with AI assistance.** An AI assistant drafted the questions, reference answers, judge
  test cases and the second scoring pass. A script checks that every evidence quote exists in the
  corpus, but no Vietnamese legal expert has reviewed them.
- **The eval set influenced some choices.** The first refusal thresholds came from calibration
  questions that were too easy. That became clear from the eval results, so the calibration set was
  made harder and the thresholds were set again. Two "unanswerable" questions were also replaced
  after a run showed that the documents did cover them. Treat the scores as slightly optimistic.
- **The judge is a small local model.** The first judge was discarded because it broke its own
  rubric. [`eval/results.md`](eval/results.md) shows how far the current one can be trusted.
- **Refusal is strict.** Some answerable questions are refused although the right passage was found.
- **Slow on a CPU.** Most of the time is spent generating. A GPU or a hosted model removes most of it.
- **No OCR.** Scanned PDFs are rejected. Tables are read as plain text.
- **No authentication or rate limits.** Docker Compose binds every port to localhost for that reason.

## Roadmap

- Stream the answer so the first words appear early
- Check that each cited passage supports its sentence, to fix wrong citation numbers
- A larger eval set reviewed by native speakers, with a held-out part that is never used for tuning
- OCR for scanned documents
- Compare BM25 on syllables with a Vietnamese word segmenter
- Authentication and background ingestion

## Licence

MIT for the code. The documents keep their own licences.

"""HTTP API and web UI."""

import logging
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator
from qdrant_client.http.exceptions import ApiException

from vnrag import __version__
from vnrag.config import get_settings
from vnrag.ingest.loaders import LOADERS, DocumentError
from vnrag.llm.clients import LLMError
from vnrag.models import RetrievalMode
from vnrag.pipeline import AskResult, IngestResult, RagPipeline, build_pipeline
from vnrag.retrieval.store import DocumentInfo

logger = logging.getLogger(__name__)
_INDEX = Path(__file__).parent / "static" / "index.html"
_READ_SIZE = 1024 * 1024


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    mode: RetrievalMode | None = None
    top_k: int | None = Field(default=None, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    qdrant: bool
    llm: bool
    llm_model: str
    chunks: int


def _save_upload(upload: UploadFile, target: Path, max_bytes: int) -> None:
    written = 0
    with target.open("wb") as handle:
        while data := upload.file.read(_READ_SIZE):
            written += len(data)
            if written > max_bytes:
                raise HTTPException(413, f"file is larger than {max_bytes // _READ_SIZE} MB")
            handle.write(data)


def create_app(pipeline: RagPipeline | None = None) -> FastAPI:
    """Build the app. Tests pass a pipeline made of fakes; production loads the real one."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if pipeline is None:
            logging.basicConfig(level=logging.INFO)
        rag = pipeline or build_pipeline(get_settings())
        rag.store.ensure_collection()
        app.state.pipeline = rag
        yield

    app = FastAPI(title="vietnamese-rag-qa", version=__version__, lifespan=lifespan)

    def rag(request: Request) -> RagPipeline:
        current: RagPipeline = request.app.state.pipeline
        return current

    @app.exception_handler(LLMError)
    def llm_failed(_: Request, exc: LLMError) -> JSONResponse:
        logger.error("LLM failure: %s", exc)
        return JSONResponse({"detail": str(exc)}, status_code=502)

    @app.exception_handler(ApiException)
    def store_failed(_: Request, exc: ApiException) -> JSONResponse:
        logger.error("Qdrant failure: %s", exc)
        return JSONResponse({"detail": "vector store is unavailable"}, status_code=503)

    # Handlers are plain functions so FastAPI runs the blocking model calls in its thread pool.
    @app.post("/ingest")
    def ingest(
        request: Request,
        file: Annotated[UploadFile, File()],
        title: Annotated[str | None, Form(max_length=300)] = None,
    ) -> IngestResult:
        name = PurePosixPath((file.filename or "").replace("\\", "/")).name
        suffix = Path(name).suffix.lower()
        if suffix not in LOADERS:
            raise HTTPException(415, f"unsupported file type; use one of {sorted(LOADERS)}")
        service = rag(request)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"upload{suffix}"
            _save_upload(file, path, service.settings.max_upload_mb * _READ_SIZE)
            try:
                return service.ingest(path, file=name, title=title)
            except DocumentError as exc:
                message = str(exc).replace(path.name, name)
                raise HTTPException(422, message) from exc

    @app.post("/ask")
    def ask(request: Request, body: AskRequest) -> AskResult:
        return rag(request).ask(body.question, body.mode, body.top_k)

    @app.get("/documents")
    def documents(request: Request) -> list[DocumentInfo]:
        return rag(request).store.documents()

    @app.get("/health")
    def health(request: Request) -> JSONResponse:
        service = rag(request)
        try:
            chunks, qdrant = service.store.count(), True
        except Exception:  # any failure here means the store is not usable
            logger.exception("Qdrant health check failed")
            chunks, qdrant = 0, False
        llm = service.llm.is_ready()
        body = Health(
            status="ok" if qdrant and llm else "degraded",
            version=__version__,
            qdrant=qdrant,
            llm=llm,
            llm_model=service.llm.name,
            chunks=chunks,
        )
        return JSONResponse(body.model_dump(), status_code=200 if body.status == "ok" else 503)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(_INDEX)

    return app


app = create_app()

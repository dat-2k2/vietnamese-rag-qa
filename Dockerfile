FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Dependencies change rarely, so they get their own layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

FROM python:3.12-slim
RUN useradd --uid 10001 --create-home app && mkdir -p /models /app/data && chown app /models /app/data
WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY scripts ./scripts
ENV PATH=/app/.venv/bin:$PATH HF_HOME=/models PYTHONUNBUFFERED=1
USER app
EXPOSE 8000
CMD ["uvicorn", "vnrag.api:app", "--host", "0.0.0.0", "--port", "8000"]

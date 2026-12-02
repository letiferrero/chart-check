# Backend: the FastAPI model API.

# Stage 1: install the locked dependencies and the chart_check package.
FROM python:3.12-slim AS builder

RUN pip install --no-cache-dir "uv>=0.13.9,<0.14.0"
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first, so changing the code does not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

# Stage 2: only what is needed to run.
FROM python:3.12-slim

RUN useradd --create-home app
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY models/model_multilabel_test.keras /app/models/

# Hosts such as Cloud Run replace PORT with their own value.
# Without MODEL_PATH the API returns the mock instead.
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PORT=8001 \
    MODEL_PATH=/app/models/model_multilabel_test.keras \
    TF_CPP_MIN_LOG_LEVEL=2

USER app
EXPOSE 8001
CMD ["sh", "-c", "exec uvicorn chart_check.api.main:app --host 0.0.0.0 --port $PORT"]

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

# The public SigLIP base used by the SigLIP models, at the pinned revision,
# so the service never downloads ~0.8 GB at startup (Cloud Run keeps files
# in memory). The revision comes from the code, so the two cannot drift.
ENV HF_HOME=/app/hf
RUN .venv/bin/python -c "from huggingface_hub import snapshot_download; from chart_check.api.siglip import MODEL_ID, REVISION; snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=[\"*.json\", \"*.safetensors\", \"*.model\", \"*.txt\"])"

# Stage 2: only what is needed to run.
FROM python:3.12-slim

# Tesseract reads the axis numbers for the rule-based axis check
# (src/chart_check/axis_check.py); without it the API skips that check.
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home app
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/hf /app/hf
# The models are not in the image: they are downloaded from the bucket
# (MODELS_BUCKET) into this folder the first time they are used.
RUN mkdir -p /app/models/cache && chown -R app /app/models

# Hosts such as Cloud Run replace PORT with their own value.
# charts_models is public, so no Google login is needed to read it.
# DEFAULT_MODEL is used when a request names no model; without access to
# the bucket the API answers with the mock instead.
# CHART_DETECTOR says whether an upload is a chart at all (POST /check-chart).
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PORT=8001 \
    MODELS_BUCKET=gs://charts_models/ \
    DEFAULT_MODEL=siglip_sequential_10k_real_binary \
    CHART_DETECTOR=gs://charts_models/chart_detector/efficientnet_b0_chart_detector_bin/deployment/chart_detector.keras \
    MODELS_CACHE_DIR=/app/models/cache \
    TF_CPP_MIN_LOG_LEVEL=2     HF_HOME=/app/hf     HF_HUB_OFFLINE=1

USER app
EXPOSE 8001
CMD ["sh", "-c", "exec uvicorn chart_check.api.main:app --host 0.0.0.0 --port $PORT"]

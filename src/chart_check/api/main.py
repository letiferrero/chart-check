
import json
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from chart_check.api.predictor import ChartModel, build_response
from chart_check.api.schemas import (
    PredictionResponse,
    ErrorResponse,
)
from fastapi.middleware.cors import CORSMiddleware


DEFAULT_MODEL_PATH = Path("models/model_multilabel_test.keras")


@lru_cache(maxsize=1)
def get_model():
    """Return the model to use, or None for the mock.

    MODEL_PATH chooses the file. Without it, the default file in models/
    is used when it exists. MODEL_PATH set to nothing forces the mock.
    """
    path = os.environ.get("MODEL_PATH")
    if path is None and DEFAULT_MODEL_PATH.exists():
        path = DEFAULT_MODEL_PATH
    return ChartModel(path) if path else None


@asynccontextmanager
async def lifespan(app):
    # Load the model at startup: a wrong path stops the server immediately,
    # and the first visitor does not wait for the loading.
    model = get_model()
    if model is None:
        print("Chart Check API: no model found, using the mock.", flush=True)
    else:
        print(f"Chart Check API: using model {model.version}.", flush=True)
    yield


app = FastAPI(
    title="Chart Check API",
    description="Detect potential misleading chart design issues.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

MAX_FILE_SIZE = 10_000_000
ALLOWED_TYPES = {"image/png", "image/jpeg"}
ALLOWED_FORMATS = {"PNG", "JPEG"}

MOCK_PATH = Path(__file__).with_name("mock_response.json")


@app.get("/")
def root():
    return {"message": "Welcome to Chart Check API"}


@app.get("/health")
def health():
    model = get_model()
    return {
        "status": "ok",
        "model_version": model.version if model else "mock-v0.1",
        "is_mock": model is None,
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Invalid or corrupted image",
        },
        413: {
            "model": ErrorResponse,
            "description": "File exceeds the maximum size",
        },
        415: {
            "model": ErrorResponse,
            "description": "Unsupported image format",
        },
    },
)
async def predict(file: UploadFile = File(...)):

    # Validate MIME type
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported format. Please upload a PNG or JPEG image.",
        )

    # Validate file size
    contents = await file.read(MAX_FILE_SIZE + 1)

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the maximum size of 10 MB.",
        )

    # Validate image integrity and actual format
    try:
        with Image.open(BytesIO(contents)) as image:
            if image.format not in ALLOWED_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail="Unsupported image format.",
                )

            image.verify()

    except (UnidentifiedImageError, OSError, ValueError,
            Image.DecompressionBombError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image.",
        )

    model = get_model()

    # Without a model, return simulated predictions
    if model is None:
        with MOCK_PATH.open(encoding="utf-8") as mock_file:
            return json.load(mock_file)

    # verify() leaves the image unusable, so it is opened and read again.
    try:
        image = Image.open(BytesIO(contents))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError,
            Image.DecompressionBombError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image.",
        )

    # Runs in a thread, so the server keeps answering meanwhile.
    scores = await run_in_threadpool(model.scores, image)
    return build_response(scores, model.version)

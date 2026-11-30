
import json
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from chart_check.api.schemas import (
    PredictionResponse,
    ErrorResponse,
)
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Chart Check API",
    description="Detect potential misleading chart design issues.",
    version="0.1.0",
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
    return {
        "status": "ok",
        "model_version": "mock-v0.1",
        "is_mock": True,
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

    # Return simulated predictions
    with MOCK_PATH.open(encoding="utf-8") as mock_file:
        response = json.load(mock_file)

    return response

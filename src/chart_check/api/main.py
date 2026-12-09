
import json
import os
from contextlib import asynccontextmanager
from functools import lru_cache, partial
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from chart_check.api import media
from chart_check.api.gate import GATE_DISCLAIMER, NOT_A_CHART_MESSAGE, get_gate
from chart_check.api.model_store import (
    DEFAULT_CACHE_DIR,
    MAX_LOADED_MODELS,
    LocalModels,
    ModelStore,
    ModelStoreError,
    RemoteModel,
    UnknownModelError,
)
from chart_check.api.predictor import load_detector, load_model, predict_response
from chart_check.api.schemas import (
    ChartCheckResponse,
    ErrorResponse,
    ModelsResponse,
    PredictionResponse,
)
from fastapi.middleware.cors import CORSMiddleware


DEFAULT_MODEL_PATH = Path("models/model_multilabel_test.keras")


def get_model():
    """Return the model used when a request names none, or None for the mock.

    Not cached here: a model from the bucket or from a link is checked again
    by its own cache (ModelStore, RemoteModel), so new weights published
    under the same name reach the requests without a model too.
    """
    return get_default_source()()


@lru_cache(maxsize=1)
def get_default_source():
    """Return a function giving the default model, chosen once, in order:

    1. MODEL_PATH, when not empty: a gs://bucket/.../file address or an
       https:// link (kept up to date), or a local .keras or .pt file.
    2. DEFAULT_MODEL: a name from GET /models, from LOCAL_MODELS_DIR or the
       bucket. If the bucket cannot be read, the mock is used meanwhile.
    3. Without MODEL_PATH at all, the default file in models/ if it exists.
    Otherwise (e.g. MODEL_PATH set to nothing), the mock.
    """
    path = os.environ.get("MODEL_PATH")
    if path:
        if path.startswith(("gs://", "https://")):
            return RemoteModel(path).get
        return _fixed(load_model(path))

    name = os.environ.get("DEFAULT_MODEL")
    local = get_local_models()
    if name and local is not None and name in local.names():
        return partial(local.get, name)
    store = get_store()
    if name and store is not None:
        return partial(_model_from_store, store, name)

    if path is None and DEFAULT_MODEL_PATH.exists():
        return _fixed(load_model(DEFAULT_MODEL_PATH))
    return _fixed(None)


def _fixed(model):
    """A local file does not change while the API runs: loaded once."""
    return lambda: model


def _model_from_store(store, name):
    try:
        return store.get(name)
    except ModelStoreError as error:
        print(f"Chart Check API: {error}", flush=True)
        print("Chart Check API: the bucket cannot be read, using the mock.", flush=True)
    except UnknownModelError:
        print(f"Chart Check API: DEFAULT_MODEL {name} is not in the bucket, using the mock.", flush=True)
    return None


@lru_cache(maxsize=1)
def get_store():
    """Return the models of the bucket in MODELS_BUCKET, or None without it."""
    uri = os.environ.get("MODELS_BUCKET")
    if not uri:
        return None
    cache_dir = os.environ.get("MODELS_CACHE_DIR") or DEFAULT_CACHE_DIR
    return ModelStore(uri, cache_dir=cache_dir)


@lru_cache(maxsize=1)
def get_local_models():
    """Return the models of the folder in LOCAL_MODELS_DIR, or None without it."""
    folder = os.environ.get("LOCAL_MODELS_DIR")
    return LocalModels(folder) if folder else None


# The images the chart detector scores below this are not considered charts.
# The model's own default is 0.5; on its test set 0.2 wrongly warns about
# fewer real charts (87 of 2077 instead of 109) and still lets through only
# 1 of 1500 other images.
DEFAULT_CHART_THRESHOLD = 0.2


@lru_cache(maxsize=1)
def get_detector_source():
    """Return a function giving the chart detector, or None without one.

    CHART_DETECTOR is a gs://bucket/.../file.keras address or an https://
    link (kept up to date, like MODEL_PATH), or a local .keras file.
    """
    source = os.environ.get("CHART_DETECTOR")
    if not source:
        return None
    if source.startswith(("gs://", "https://")):
        return RemoteModel(source, loader=load_detector).get
    return _fixed(load_detector(source))


def chart_threshold():
    return float(os.environ.get("CHART_THRESHOLD") or DEFAULT_CHART_THRESHOLD)


# A blank image: the first computation of a model is much slower than the
# next ones, so each model makes one at the start, not for the first visitor.
def _blank_image():
    return Image.new("RGB", (224, 224), "white")


def _warm_detector():
    """Load the chart detector and let it score once."""
    try:
        source = get_detector_source()
        if source is not None:
            detector = source()
            detector.score(_blank_image())
            print(f"Chart Check API: chart detector {detector.version} ready.", flush=True)
    except Exception as error:
        print(f"Chart Check API: the chart detector cannot be loaded: {error}", flush=True)


def _warm_model(model):
    try:
        predict_response(model, _blank_image())
        print(f"Chart Check API: model {model.version} ready.", flush=True)
    except Exception as error:
        print(f"Chart Check API: model {model.version} cannot be used: {error}", flush=True)


def _warm_models():
    """Load the other models of the bucket too (as many as stay in memory),
    and let each one predict once."""
    store = get_store()
    if store is None:
        return
    try:
        names = sorted(store.names())
    except ModelStoreError as error:
        print(f"Chart Check API: {error}", flush=True)
        return
    for name in names[:MAX_LOADED_MODELS]:
        try:
            model = store.get(name)
        except Exception as error:
            print(f"Chart Check API: model {name} cannot be loaded: {error}", flush=True)
            continue
        _warm_model(model)


@asynccontextmanager
async def lifespan(app):
    # Load the model at startup: a wrong path stops the server immediately,
    # and the first visitor does not wait for the loading.
    model = get_model()
    if model is None:
        print("Chart Check API: no model found, using the mock.", flush=True)
    else:
        print(f"Chart Check API: using model {model.version}.", flush=True)
    # The chart gate (CHART_GATE_PATH, docs/gate.md) is loaded now too.
    gate = get_gate()
    if gate is not None:
        print(f"Chart Check API: chart gate {gate.version} on (threshold {gate.threshold:.4f}).", flush=True)
    # The detector and the other models load before the first request too.
    # Not in the background: Cloud Run gives an instance CPU only while it
    # starts or answers, so a background load stalls on an idle instance.
    # A failure here is printed and does not stop the start.
    _warm_detector()
    if model is not None:
        _warm_model(model)
    _warm_models()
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
    status = {
        "status": "ok",
        "model_version": model.version if model else "mock-v0.1",
        "is_mock": model is None,
    }
    gate = get_gate()
    if gate is not None:
        status["chart_gate"] = gate.version
    return status


@app.get("/media/{path:path}", include_in_schema=False)
async def site_media(path: str):
    """The real charts of the website's examples and quiz (see api/media.py)."""
    try:
        content = await run_in_threadpool(media.read, path)
    except ModelStoreError as error:
        print(f"Chart Check API: {error}", flush=True)
        raise HTTPException(status_code=503, detail="The site media cannot be read.")
    if content is None:
        raise HTTPException(status_code=404, detail="Not found.")
    return Response(content, media_type=media.media_type(path),
                    headers={"Cache-Control": "public, max-age=3600"})


@app.get(
    "/models",
    response_model=ModelsResponse,
    responses={503: {"model": ErrorResponse, "description": "Bucket unreachable"}},
)
async def list_models():
    """The models that /predict accepts in its "model" parameter."""
    store = get_store()
    local = get_local_models()
    # May check the bucket or the link again: in a thread, like /predict.
    default = await run_in_threadpool(get_model)
    names = list(local.names()) if local is not None else []
    if store is not None:
        try:
            names += [name for name in await run_in_threadpool(store.names) if name not in names]
        except ModelStoreError as error:
            print(f"Chart Check API: {error}", flush=True)
            raise HTTPException(status_code=503, detail="The model bucket cannot be read.")
    return {
        "models": names,
        "default": default.version if default else None,
    }


async def choose_model(name):
    """The model a request asked for, or the default one when it named none."""
    if not name:
        return await run_in_threadpool(get_model)

    local = get_local_models()
    store = get_store()
    if local is not None and name in local.names():
        store = local  # a model of this computer comes before the bucket
    if store is None:
        raise HTTPException(status_code=404, detail="No model bucket is configured.")
    try:
        # Downloading and loading take a while, so they run in a thread.
        return await run_in_threadpool(store.get, name)
    except UnknownModelError:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown or unsupported model: {name}. See GET /models.",
        )
    except ModelStoreError as error:
        print(f"Chart Check API: {error}", flush=True)
        raise HTTPException(status_code=503, detail="The model cannot be downloaded.")
    except ValueError as error:  # a model that does not give 12 scores
        raise HTTPException(status_code=500, detail=f"Model {name} cannot be used: {error}")
    except Exception as error:  # e.g. a newer Keras, or another architecture
        print(f"Chart Check API: model {name} cannot be loaded: {error}", flush=True)
        raise HTTPException(
            status_code=500,
            detail=(
                f"Model {name} cannot be loaded: it was saved with a newer "
                "Keras or has an architecture this API does not know."
            ),
        )


UPLOAD_ERRORS = {
    400: {"model": ErrorResponse, "description": "Invalid or corrupted image"},
    413: {"model": ErrorResponse, "description": "File exceeds the maximum size"},
    415: {"model": ErrorResponse, "description": "Unsupported image format"},
}


async def read_upload(file):
    """Return the bytes of an uploaded PNG or JPEG, or raise the HTTP error."""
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

    return contents


def open_image(contents):
    """Open checked image bytes as a PIL image."""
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
    return image


@app.post(
    "/predict",
    response_model=PredictionResponse,
    response_model_exclude_none=True,
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Invalid or corrupted image",
        },
        413: {
            "model": ErrorResponse,
            "description": "File exceeds the maximum size",
        },
        404: {
            "model": ErrorResponse,
            "description": "Unknown model",
        },
        415: {
            "model": ErrorResponse,
            "description": "Unsupported image format",
        },
        503: {
            "model": ErrorResponse,
            "description": "The model cannot be downloaded",
        },
    },
)
async def predict(
    file: UploadFile = File(...),
    model_name: str | None = Query(
        None,
        alias="model",
        description="A name from GET /models. Without it, the default model.",
    ),
    skip_chart_check: bool = Query(
        False,
        description=(
            "Analyze the image even if the chart detector says it is not a "
            "chart: the visitor asked for it after a refusal (Analyze anyway)."
        ),
    ),
):

    contents = await read_upload(file)
    model = await choose_model(model_name)

    # Without a model, return simulated predictions
    if model is None:
        with MOCK_PATH.open(encoding="utf-8") as mock_file:
            return json.load(mock_file)

    image = open_image(contents)

    # The visitor chose "Analyze anyway" after the detector refused the image:
    # no detector, no gate, the model answers directly.
    if skip_chart_check:
        result = await run_in_threadpool(predict_response, model, image)
        return result

    # The chart detector (CHART_DETECTOR) first checks that the upload is a
    # chart: if it is not, nothing is analyzed. If the detector cannot run,
    # the chart is analyzed anyway.
    detection = await detect_chart_or_none(image)
    if detection is not None and not detection["is_chart"]:
        return not_chart_response(model.version, detection)

    # With a chart gate, it first checks that the upload is a chart
    # (docs/gate.md); without one, the model answers directly.
    gate = await run_in_threadpool(get_gate)
    if gate is not None:
        result = await run_in_threadpool(gate.respond, model, image)
    else:
        # Runs in a thread, so the server keeps answering meanwhile.
        result = await run_in_threadpool(predict_response, model, image)
    if detection is not None and "is_chart" not in result:
        result.update(
            is_chart=True,
            chart_score=detection["score"],
            gate_version=detection["model_version"],
        )
    return result


async def get_detector():
    """The chart detector, or None when none is configured.

    Raises HTTPException when it is configured but cannot be loaded.
    """
    source = get_detector_source()
    if source is None:
        return None
    try:
        return await run_in_threadpool(source)
    except ModelStoreError as error:
        print(f"Chart Check API: {error}", flush=True)
        raise HTTPException(status_code=503, detail="The chart detector cannot be downloaded.")
    except Exception as error:
        print(f"Chart Check API: the chart detector cannot be loaded: {error}", flush=True)
        raise HTTPException(status_code=500, detail="The chart detector cannot be loaded.")


async def detect_chart(detector, image):
    """The chart detector's answer for one image."""
    score = await run_in_threadpool(detector.score, image)
    threshold = chart_threshold()
    return {
        "is_chart": score >= threshold,
        "score": round(score, 4),
        "threshold": threshold,
        "model_version": detector.version,
        "message": NOT_A_CHART_MESSAGE,
        "disclaimer": GATE_DISCLAIMER,
    }


async def detect_chart_or_none(image):
    """detect_chart, or None without a detector or when it fails."""
    try:
        detector = await get_detector()
        return None if detector is None else await detect_chart(detector, image)
    except Exception as error:
        detail = getattr(error, "detail", error)
        print(f"Chart Check API: chart detector skipped: {detail}", flush=True)
        return None


def not_chart_response(model_version, detection):
    """The /predict answer for an upload that is not a chart: no scores at all,
    in the same form as the chart gate's (docs/gate.md)."""
    return {
        "model_version": model_version,
        "is_mock": False,
        "issue_scores": [],
        "warnings": [],
        "disclaimer": detection["disclaimer"],
        "is_chart": False,
        "chart_score": detection["score"],
        "gate_version": detection["model_version"],
        "message": detection["message"],
    }


@app.post(
    "/check-chart",
    response_model=ChartCheckResponse,
    responses={
        **UPLOAD_ERRORS,
        404: {"model": ErrorResponse, "description": "No chart detector configured"},
        503: {"model": ErrorResponse, "description": "The detector cannot be downloaded"},
    },
)
async def check_chart(file: UploadFile = File(...)):
    """Say whether the image looks like a chart, as soon as it is chosen.

    /predict refuses the same images, so the page can stop there.
    """
    contents = await read_upload(file)
    detector = await get_detector()
    if detector is None:
        raise HTTPException(status_code=404, detail="No chart detector is configured.")
    return await detect_chart(detector, open_image(contents))

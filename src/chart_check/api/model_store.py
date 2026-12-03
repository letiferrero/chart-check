"""Finds the trained models in the Google Cloud Storage bucket and loads them.

MODELS_BUCKET points to the folder of the bucket that holds the models, e.g.
gs://charts_models/ (public: no Google login needed). Every .keras (Keras) or .pt
(PyTorch) file under it is a model. Its name is its folder, or the file name when a folder holds several.

A model is downloaded the first time it is used and kept in MODELS_CACHE_DIR,
so later starts do not download it again.
"""

import os
import threading
import time
from collections import OrderedDict
from pathlib import Path, PurePosixPath

from chart_check.api.predictor import MODEL_SUFFIXES, load_model

DEFAULT_CACHE_DIR = Path("models/cache")
LIST_TTL_SECONDS = 60
# Models kept in memory at once. The oldest one used is dropped first.
MAX_LOADED_MODELS = int(os.environ.get("MAX_LOADED_MODELS", "3"))


class UnknownModelError(LookupError):
    """The requested model is not in the bucket."""


class ModelStoreError(RuntimeError):
    """The bucket could not be read or a model could not be loaded."""


def split_gs_uri(uri):
    """gs://bucket/some/folder -> ("bucket", "some/folder/")."""
    if not uri.startswith("gs://"):
        raise ValueError(f"Not a gs:// address: {uri}")
    bucket, _, prefix = uri[len("gs://"):].partition("/")
    if not bucket:
        raise ValueError(f"No bucket in {uri}")
    if prefix and not prefix.endswith("/"):
        prefix += "/"
    return bucket, prefix


def name_models(paths, prefix):
    """Give every model file under prefix a short, unique name.

    paths are object names in the bucket. Returns {name: path}, sorted by name.
    """
    by_folder = {}
    for path in paths:
        # Notebook autosaves are copies, not models of their own.
        if not path.endswith(MODEL_SUFFIXES) or ".ipynb_checkpoints/" in path:
            continue
        relative = PurePosixPath(path[len(prefix):])
        by_folder.setdefault(str(relative.parent), []).append(path)

    names = {}
    for folder, files in by_folder.items():
        for path in files:
            stem = PurePosixPath(path).stem
            # One model in its own folder: the folder says what it is.
            name = PurePosixPath(folder).name if folder != "." and len(files) == 1 else stem
            if name in names:  # same file name in two folders
                name = f"{folder}/{stem}"
            names[name] = path
    return dict(sorted(names.items()))


def _client():
    # Imported here so the API and the tests run without Google Cloud.
    import google.auth
    import google.auth.exceptions
    from google.cloud import storage

    # Credentials come from "gcloud auth application-default login" on a
    # laptop, or from the service account on Cloud Run.
    try:
        google.auth.default()
    except google.auth.exceptions.DefaultCredentialsError:
        # No Google login: public buckets (such as charts_models) can still
        # be read anonymously.
        return storage.Client.create_anonymous_client()
    return storage.Client(project=os.environ.get("GOOGLE_CLOUD_PROJECT"))


def download(bucket_name, path, cache_dir, client=None):
    """Download one object unless the cache already has it. Returns the local path."""
    target = Path(cache_dir) / bucket_name / path
    if target.exists():
        return target

    client = client or _client()
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    try:
        client.bucket(bucket_name).blob(path).download_to_filename(partial)
    except Exception as error:
        partial.unlink(missing_ok=True)
        raise ModelStoreError(f"Could not download gs://{bucket_name}/{path}: {error}") from error
    # A file appears in the cache only once it is complete.
    partial.replace(target)
    return target


def _cache_dir(cache_dir):
    return Path(cache_dir or os.environ.get("MODELS_CACHE_DIR") or DEFAULT_CACHE_DIR)


def _named_after_folder(model, path):
    """Name a model after its folder, as GET /models does, e.g.
    .../efficientnet_b0_misviz_1708_396_500_cpu/best_efficientnet_dual.pt."""
    folder = PurePosixPath(path).parent.name
    if folder:
        model.version = folder
    return model


def load_gs_model(uri, cache_dir=None):
    """Load a model from a full gs://bucket/path/file.keras address."""
    bucket, path = uri[len("gs://"):].split("/", 1)
    local = download(bucket, path, _cache_dir(cache_dir))
    return _named_after_folder(load_model(local), path)


def load_url_model(url, cache_dir=None):
    """Load a model from a public https:// link, such as
    https://storage.googleapis.com/charts_models/<folder>/<file>.pt."""
    import urllib.request
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    target = _cache_dir(cache_dir) / parts.netloc / parts.path.lstrip("/")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".part")
        try:
            with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as file:
                while chunk := response.read(1 << 20):
                    file.write(chunk)
        except Exception as error:
            partial.unlink(missing_ok=True)
            raise ModelStoreError(f"Could not download {url}: {error}") from error
        partial.replace(target)
    return _named_after_folder(load_model(target), parts.path)


class ModelStore:
    """The models of one bucket folder, downloaded and loaded on demand."""

    def __init__(self, uri, cache_dir=DEFAULT_CACHE_DIR, client_factory=_client, loader=load_model):
        self.bucket, self.prefix = split_gs_uri(uri)
        self.cache_dir = Path(cache_dir)
        self._client_factory = client_factory
        self._loader = loader
        self._client = None
        self._names = None
        self._listed_at = 0.0
        self._loaded = OrderedDict()
        self._lock = threading.Lock()

    def client(self):
        if self._client is None:
            self._client = self._client_factory()
        return self._client

    def names(self):
        """{name: object path} of the models in the bucket, refreshed every minute."""
        if self._names is None or time.monotonic() - self._listed_at > LIST_TTL_SECONDS:
            try:
                blobs = self.client().list_blobs(self.bucket, prefix=self.prefix)
                self._names = name_models((blob.name for blob in blobs), self.prefix)
            except Exception as error:
                raise ModelStoreError(f"Could not list gs://{self.bucket}/{self.prefix}: {error}") from error
            self._listed_at = time.monotonic()
        return self._names

    def get(self, name):
        """Return the loaded model called name, downloading it if needed."""
        # One load at a time: two visitors asking for a new model at once
        # must not download it twice.
        with self._lock:
            if name in self._loaded:
                self._loaded.move_to_end(name)
                return self._loaded[name]

            path = self.names().get(name)
            if path is None:
                raise UnknownModelError(name)

            local = download(self.bucket, path, self.cache_dir, self.client())
            model = self._loader(local)
            model.version = name

            self._loaded[name] = model
            while len(self._loaded) > MAX_LOADED_MODELS:
                self._loaded.popitem(last=False)
            return model

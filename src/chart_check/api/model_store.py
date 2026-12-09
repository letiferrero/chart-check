"""Finds the trained models in the Google Cloud Storage bucket and loads them.

MODELS_BUCKET points to the folder of the bucket that holds the models, e.g.
gs://chart-check-jp-models/ (private: read with the Cloud Run service
account). Every .keras (Keras) or .pt (PyTorch) file under it is named after
its folder, or after the file when a folder holds several. Only the names in SUPPORTED_MODELS are offered: the
bucket also holds models this API cannot serve (binary-only models, other
architectures).

A model is downloaded the first time it is used and kept in MODELS_CACHE_DIR.
The cache is keyed by the object's generation, so new weights published under
the same name are downloaded again instead of the old copy being reused.
"""

import json
import os
import shutil
import threading
import time
from collections import OrderedDict
from pathlib import Path, PurePosixPath

from chart_check.api.predictor import MODEL_SUFFIXES, load_model

DEFAULT_CACHE_DIR = Path("models/cache")
LIST_TTL_SECONDS = 60
# Models kept in memory at once. The oldest one used is dropped first.
MAX_LOADED_MODELS = int(os.environ.get("MAX_LOADED_MODELS", "3"))

# The models of the bucket that this API can serve: 12 issue scores, an
# architecture it knows and a Keras version it can read. Add a name here (or
# in the SUPPORTED_MODELS variable, comma separated) once it has been checked.
# efficientnet_b0_frozen_best, efficientnet_b0_misviz_1708_396_500_cpu and
# efficientnet_b0_train_small_multilabel were removed on 2026-12-04: on the
# site they did not give useful results. efficientnet_b0_keras_synth10k_to_real
# was removed on 2026-12-07: the EfficientNet is being retrained from scratch.
DEFAULT_SUPPORTED_MODELS = (
    # Smoke-tested on Cloud Run on 2026-12-04 (see docs/siglip_deployment.md).
    "siglip_sequential_10k_real_binary",
    # Added on 2026-12-07 (see docs/cnn_deployment.md).
    "cnn_from_scratch_real_only",
    # Added on 2026-12-07 (see docs/efficientnet_deployment.md).
    "efficientnet_b0_sequential_10k_real",
)


def supported_models():
    """The allowlist: SUPPORTED_MODELS if set, else DEFAULT_SUPPORTED_MODELS."""
    value = os.environ.get("SUPPORTED_MODELS")
    if value is None:
        return frozenset(DEFAULT_SUPPORTED_MODELS)
    return frozenset(name.strip() for name in value.split(",") if name.strip())


class UnknownModelError(LookupError):
    """The requested model is not in the bucket, or not one this API serves."""


class ModelStoreError(RuntimeError):
    """The bucket could not be read or a model could not be downloaded."""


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


# Folders that say how a model was saved, not which model it is: the model in
# .../efficientnet_b0_keras_synth10k_to_real/deployment/ is named after the
# folder above.
GENERIC_FOLDERS = frozenset({"deployment"})


def folder_name(folder):
    """The name of the folder that says which model it holds."""
    folder = PurePosixPath(folder)
    while folder.name in GENERIC_FOLDERS and folder.parent.name:
        folder = folder.parent
    return folder.name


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
            name = folder_name(folder) if folder != "." and len(files) == 1 else stem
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
        # No Google login: public buckets (such as the archive charts_models)
        # can still be read anonymously.
        return storage.Client.create_anonymous_client()
    return storage.Client(project=os.environ.get("GOOGLE_CLOUD_PROJECT"))


def _write_atomically(target, write):
    """Run write(partial_path), then move the result to target.

    A file appears in the cache only once it is complete.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    try:
        write(partial)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(target)


def download(bucket_name, path, cache_dir, client=None, generation=None):
    """Return a local copy of one generation of an object, downloading it if needed.

    Without generation, the object's current generation is asked first. Each
    generation has its own folder, so a replaced object is never served from
    an old copy; older generations of the same object are deleted.
    """
    client = client or _client()
    try:
        if generation is None:
            blob = client.bucket(bucket_name).get_blob(path)
            if blob is None:
                raise FileNotFoundError(f"gs://{bucket_name}/{path} does not exist")
            generation = blob.generation

        object_dir = Path(cache_dir) / bucket_name / path
        if object_dir.is_file():  # a copy from the old, unversioned layout
            object_dir.unlink()
        target = object_dir / str(generation) / PurePosixPath(path).name
        if not target.exists():
            blob = client.bucket(bucket_name).blob(path, generation=generation)
            _write_atomically(target, blob.download_to_filename)
    except Exception as error:
        raise ModelStoreError(f"Could not download gs://{bucket_name}/{path}: {error}") from error

    for old in object_dir.iterdir():
        if old.is_dir() and old.name != str(generation):
            shutil.rmtree(old, ignore_errors=True)
    return target


def _cache_dir(cache_dir):
    return Path(cache_dir or os.environ.get("MODELS_CACHE_DIR") or DEFAULT_CACHE_DIR)


def _named_after_folder(model, path):
    """Name a model after its folder, as GET /models does, e.g.
    .../efficientnet_b0_misviz_1708_396_500_cpu/best_efficientnet_dual.pt."""
    folder = folder_name(PurePosixPath(path).parent)
    if folder:
        model.version = folder
    return model


def load_gs_model(uri, cache_dir=None):
    """Load a model from a full gs://bucket/path/file.keras address."""
    return RemoteModel(uri, cache_dir).get()


def fetch_url(url, cache_dir=None):
    """Return a local copy of a public https:// file, up to date with the server.

    The ETag and Last-Modified of the copy are kept next to it and sent back
    to the server: an unchanged file is answered with 304 and not downloaded
    again, a changed one replaces the copy. If the server cannot be reached,
    an existing copy is used and the fact is logged.
    """
    import urllib.error
    import urllib.request
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    target = _cache_dir(cache_dir) / parts.netloc / parts.path.lstrip("/")
    validators_file = target.with_name(target.name + ".validators.json")

    headers = {}
    if target.exists() and validators_file.exists():
        validators = json.loads(validators_file.read_text())
        if validators.get("etag"):
            headers["If-None-Match"] = validators["etag"]
        if validators.get("last_modified"):
            headers["If-Modified-Since"] = validators["last_modified"]

    try:
        response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)
    except urllib.error.HTTPError as error:
        if error.code == 304 and target.exists():
            return target  # unchanged on the server
        raise ModelStoreError(f"Could not download {url}: {error}") from error
    except OSError as error:
        if target.exists():
            print(f"Chart Check API: {url} cannot be checked ({error}); "
                  "using the copy downloaded earlier.", flush=True)
            return target
        raise ModelStoreError(f"Could not download {url}: {error}") from error

    with response:
        def write(partial):
            with partial.open("wb") as file:
                while chunk := response.read(1 << 20):
                    file.write(chunk)

        try:
            _write_atomically(target, write)
        except OSError as error:
            raise ModelStoreError(f"Could not download {url}: {error}") from error
        validators_file.write_text(json.dumps({
            "etag": response.headers.get("ETag"),
            "last_modified": response.headers.get("Last-Modified"),
        }))
    return target


def load_url_model(url, cache_dir=None):
    """Load a model from a public https:// link, such as
    https://storage.googleapis.com/charts_models/<folder>/<file>.pt."""
    return RemoteModel(url, cache_dir).get()


class RemoteModel:
    """One model at a gs:// or https:// address, kept loaded and up to date.

    get() checks the address again at most every LIST_TTL_SECONDS (the
    object's generation, or the link's ETag / Last-Modified) and loads the
    weights again only when they changed. If the check fails, the weights
    already loaded are kept.
    """

    def __init__(self, source, cache_dir=None, loader=None):
        """loader turns the local copy into a model: load_model by default."""
        if not source.startswith(("gs://", "https://", "http://")):
            raise ValueError(f"Not a gs:// or https:// address: {source}")
        self.source = source
        self.cache_dir = cache_dir
        self._loader = loader
        self._model = None
        self._version = None   # what identifies the weights loaded
        self._checked_at = 0.0
        self._lock = threading.Lock()

    def _fetch(self):
        """(local copy of the current weights, object path, version)."""
        from urllib.parse import urlsplit

        if self.source.startswith("gs://"):
            bucket, path = self.source[len("gs://"):].split("/", 1)
            # The copy's folder is the object's generation.
            local = download(bucket, path, _cache_dir(self.cache_dir))
            return local, path, str(local)
        local = fetch_url(self.source, self.cache_dir)
        # fetch_url rewrites the copy only when the server sends new weights.
        stat = local.stat()
        return local, urlsplit(self.source).path, (stat.st_mtime_ns, stat.st_size)

    def get(self):
        with self._lock:
            fresh = time.monotonic() - self._checked_at <= LIST_TTL_SECONDS
            if self._model is not None and fresh:
                return self._model
            try:
                local, path, version = self._fetch()
            except ModelStoreError as error:
                if self._model is None:
                    raise
                print(f"Chart Check API: {error}; keeping the weights already loaded.", flush=True)
            else:
                if self._model is None or version != self._version:
                    loader = self._loader or load_model
                    self._model = _named_after_folder(loader(local), path)
                    self._version = version
            self._checked_at = time.monotonic()
            return self._model


class ModelStore:
    """The supported models of one bucket folder, downloaded and loaded on demand."""

    def __init__(self, uri, cache_dir=DEFAULT_CACHE_DIR, client_factory=_client,
                 loader=load_model, supported=None):
        """supported: the names that may be offered; None means supported_models()."""
        self.bucket, self.prefix = split_gs_uri(uri)
        self.cache_dir = Path(cache_dir)
        self.supported = supported_models() if supported is None else frozenset(supported)
        self._client_factory = client_factory
        self._loader = loader
        self._client = None
        self._objects = None      # {name: (object path, generation)}
        self._listed_at = 0.0
        self._list_error = None
        self._loaded = OrderedDict()  # {name: (generation, model)}
        self._lock = threading.Lock()

    def client(self):
        if self._client is None:
            self._client = self._client_factory()
        return self._client

    def _list(self):
        """{name: (path, generation)} of the supported models, refreshed every minute.

        If the bucket cannot be read, the previous list is kept; without one,
        the error is raised again for a minute instead of asking the bucket
        on every request.
        """
        if self._listed_at and time.monotonic() - self._listed_at <= LIST_TTL_SECONDS:
            if self._objects is None:
                raise ModelStoreError(self._list_error)
            return self._objects

        self._listed_at = time.monotonic()
        try:
            blobs = list(self.client().list_blobs(self.bucket, prefix=self.prefix))
        except Exception as error:
            self._list_error = f"Could not list gs://{self.bucket}/{self.prefix}: {error}"
            if self._objects is None:
                raise ModelStoreError(self._list_error) from error
            print(f"Chart Check API: {self._list_error}; using the previous list.", flush=True)
            return self._objects
        generations = {blob.name: blob.generation for blob in blobs}
        named = name_models(generations, self.prefix)
        self._objects = {
            name: (path, generations[path])
            for name, path in named.items()
            if name in self.supported
        }
        return self._objects

    def names(self):
        """{name: object path} of the supported models in the bucket."""
        return {name: path for name, (path, _) in self._list().items()}

    def get(self, name):
        """Return the loaded model called name, downloading it if needed.

        A model whose weights changed in the bucket is downloaded and loaded
        again (within LIST_TTL_SECONDS of the change).
        """
        # One load at a time: two visitors asking for a new model at once
        # must not download it twice.
        with self._lock:
            entry = self._list().get(name)
            if entry is None:
                raise UnknownModelError(name)
            path, generation = entry

            if name in self._loaded and self._loaded[name][0] == generation:
                self._loaded.move_to_end(name)
                return self._loaded[name][1]

            local = download(self.bucket, path, self.cache_dir, self.client(), generation)
            model = self._loader(local)
            model.version = name

            self._loaded[name] = (generation, model)
            self._loaded.move_to_end(name)
            while len(self._loaded) > MAX_LOADED_MODELS:
                self._loaded.popitem(last=False)
            return model


class LocalModels:
    """Models in a folder of this computer (LOCAL_MODELS_DIR), to try them
    before they are published to the bucket.

    Each model is in its own subfolder and is named after it, e.g.
    models/local/cnn_from_scratch_real_only/cnn_from_scratch_real_only.keras is
    "cnn_from_scratch_real_only". All of them are offered: putting a model
    there is the choice. A model is loaded the first time it is asked for,
    and again when its file changes.
    """

    def __init__(self, folder, loader=None):
        """loader turns a model file into a model: load_model by default."""
        self.folder = Path(folder)
        self._loader = loader
        self._loaded = {}  # {name: ((path, mtime), model)}
        self._lock = threading.Lock()

    def names(self):
        """{name: model file} of the subfolders holding exactly one model file."""
        if not self.folder.is_dir():
            return {}
        names = {}
        for folder in sorted(self.folder.iterdir()):
            if not folder.is_dir():
                continue
            files = [path for path in folder.iterdir() if path.name.endswith(MODEL_SUFFIXES)]
            if len(files) == 1:
                names[folder.name] = files[0]
            elif files:
                print(f"Chart Check API: {folder} holds {len(files)} model files; "
                      "keep only one to offer it.", flush=True)
        return names

    def get(self, name):
        with self._lock:
            path = self.names().get(name)
            if path is None:
                raise UnknownModelError(name)
            key = (path, path.stat().st_mtime_ns)
            if name not in self._loaded or self._loaded[name][0] != key:
                model = (self._loader or load_model)(path)
                model.version = name
                self._loaded[name] = (key, model)
            return self._loaded[name][1]

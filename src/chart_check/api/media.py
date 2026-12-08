"""The real charts the website shows (examples and quiz), served from a private
bucket.

They are real Misviz charts published on the web by third parties, so they are
neither in Git nor in a public bucket: scripts/site_media.py builds them into
SITE_MEDIA_URL (default gs://chart-check-site-media), and the website asks for
them here, through its /media/ route. Only the manifests and the chart images
that script writes can be read, and each file is kept in memory after the
first request (a few MB in all).
"""
from __future__ import annotations

import os
import re
import threading

from .model_store import ModelStoreError, _client, split_gs_uri

DEFAULT_MEDIA_URL = "gs://chart-check-site-media"
ALLOWED = re.compile(r"^(examples\.json|quiz\.json|charts/real-(train|validation|test)-\d{1,5}\.png)$")
TYPES = {".json": "application/json", ".png": "image/png"}

_cache: dict[str, bytes] = {}
_lock = threading.Lock()


def media_type(path: str) -> str:
    return TYPES[path[path.rindex("."):]]


def is_allowed(path: str) -> bool:
    return bool(ALLOWED.match(path))


def _download(path: str) -> bytes | None:
    """The file's bytes from the bucket, or None if it does not exist."""
    from google.api_core import exceptions

    bucket, prefix = split_gs_uri(os.environ.get("SITE_MEDIA_URL") or DEFAULT_MEDIA_URL)
    try:
        return _client().bucket(bucket).blob(prefix + path).download_as_bytes()
    except exceptions.NotFound:
        return None
    except Exception as error:  # network, permissions
        raise ModelStoreError(f"Could not read site media {path}: {error}") from error


def read(path: str) -> bytes | None:
    """The bytes of an allowed media file (cached), or None if not allowed or missing."""
    if not is_allowed(path):
        return None
    with _lock:
        if path in _cache:
            return _cache[path]
    content = _download(path)
    if content is not None:
        with _lock:
            _cache[path] = content
    return content

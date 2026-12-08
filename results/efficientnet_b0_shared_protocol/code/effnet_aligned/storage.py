"""Atomic local writes, hashing, and non-blocking verified cloud backups.

Local disk is the durable primary copy. Cloud uploads run in a background thread with retries and
never block GPU work. A file counts as backed up ONLY after the remote MD5 equals the local MD5
(recorded in backup_manifest.json). Historical runs and deployed models are never touched: every
write goes under the aligned run directory, and existing COMPLETE phases are never rewritten.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_b64(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


def atomic_write_text(path, text: str):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2, default=_json_default))


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def atomic_save_weights(model, path):
    """Keras requires the '.weights.h5' suffix, so the temp name keeps it."""
    path = Path(path)
    tmp = path.with_name(path.name.replace(".weights.h5", ".tmp.weights.h5"))
    model.save_weights(str(tmp))
    os.replace(tmp, path)
    return sha256_file(path)


def atomic_save_npz(path, **arrays):
    import numpy as np
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    return sha256_file(path)


class CloudBackup:
    """Background uploader: enqueue(local_path) -> gcloud storage cp -> verify MD5 -> record."""

    def __init__(self, local_root, remote_root, enabled=True, retries=5, log=print):
        self.local_root = Path(local_root)
        self.remote_root = remote_root.rstrip("/")
        self.enabled = enabled
        self.retries = retries
        self.log = log
        self.q: queue.Queue = queue.Queue()
        self._pending: set = set()
        self.manifest_path = self.local_root / "backup_manifest.json"
        self.lock = threading.Lock()
        self.status = json.loads(self.manifest_path.read_text()) if self.manifest_path.exists() else {}
        if enabled:
            threading.Thread(target=self._worker, daemon=True).start()

    def remote_for(self, local):
        return f"{self.remote_root}/{Path(local).resolve().relative_to(self.local_root.resolve()).as_posix()}"

    def enqueue(self, local):
        if self.enabled and Path(local).exists():
            with self.lock:
                if str(local) in self._pending:
                    return                      # already queued; the worker uploads the newest content
                self._pending.add(str(local))
            self.q.put(str(local))

    def _worker(self):
        while True:
            local = self.q.get()
            try:
                self._upload_verified(local)
            except Exception as e:  # never crash training
                self.log(f"[backup] giving up on {local}: {e}")
                self._record(local, None, verified=False, error=str(e))
            finally:
                self.q.task_done()

    def _upload_verified(self, local):
        with self.lock:
            self._pending.discard(str(local))
        remote = self.remote_for(local)
        err = ""
        for attempt in range(1, self.retries + 1):
            want = md5_b64(local)
            r = subprocess.run(["gcloud", "storage", "cp", "--no-user-output-enabled", local, remote], capture_output=True, text=True)
            if r.returncode == 0:
                got = self.remote_md5(remote)
                now = md5_b64(local)
                if got == now:
                    self._record(local, remote, verified=True, md5=now)
                    return
                if now != want:
                    continue                   # file was replaced locally during upload (e.g. next epoch): upload again
                err = f"md5 mismatch local={want} remote={got}"
            else:
                err = r.stderr.strip()[-300:]
            time.sleep(min(30, 2 ** attempt))
        raise RuntimeError(err)

    @staticmethod
    def remote_md5(remote):
        r = subprocess.run(["gcloud", "storage", "objects", "describe", remote, "--format=value(md5_hash)"], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    def _record(self, local, remote, verified, **kw):
        with self.lock:
            self.status[str(local)] = {"remote": remote, "verified": verified, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **kw}
            atomic_write_json(self.manifest_path, self.status)

    def wait(self, timeout=None):
        """Block until queued uploads finish (call at phase end, not per batch)."""
        if not self.enabled:
            return
        t0 = time.time()
        while self.q.unfinished_tasks:
            if timeout and time.time() - t0 > timeout:
                self.log("[backup] still uploading in background; not yet verified")
                return
            time.sleep(1)

    def verified(self, local) -> bool:
        s = self.status.get(str(local))
        return bool(s and s.get("verified") and s.get("md5") == md5_b64(local))

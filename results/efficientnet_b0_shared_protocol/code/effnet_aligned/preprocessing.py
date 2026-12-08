"""Deterministic image preparation, identical for train / validation / test / export.

Same operations as `chart_check.preprocessing.prepare_image` on repository master:
  1. alpha-composite onto white (any mode -> RGBA -> composite -> RGB)
  2. ImageOps.pad to 224x224, LANCZOS, white padding, centred (aspect ratio preserved)
Output is uint8 RGB in [0, 255]. Keras EfficientNetB0 contains its own Rescaling and
Normalization layers, so the model receives these 0..255 values directly (no /255, no
extra preprocess_input).

NOTE: José's deployed historical model (efficientnet_b0_keras_synth10k_to_real) was trained
with a plain stretch `convert("RGB").resize((224, 224))` (no white compositing, no padding).
Its preprocessing is NOT changed; this module is only for the new aligned runs.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE = 224
PREPROCESSING_NAME = "white_alpha_composite__pad_to_square_white__lanczos__224__uint8_0_255"


def prepare_image(image: Image.Image, size: int = IMAGE_SIZE) -> np.ndarray:
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, "white")
    rgb = Image.alpha_composite(background, rgba).convert("RGB")
    padded = ImageOps.pad(rgb, (size, size), method=Image.Resampling.LANCZOS, color="white", centering=(0.5, 0.5))
    arr = np.asarray(padded, dtype=np.uint8)
    assert arr.shape == (size, size, 3)
    return arr


def preprocessing_identity() -> dict:
    src = inspect.getsource(prepare_image)
    import PIL
    return {"name": PREPROCESSING_NAME, "image_size": IMAGE_SIZE, "function_sha256": hashlib.sha256(src.encode()).hexdigest(),
            "pillow_version": PIL.__version__, "output": "uint8 RGB [0,255]; model consumes float32 0..255"}


def _load_synthetic(path):
    with Image.open(path) as im:
        im.load()
        return prepare_image(im)


class ImageCache:
    """Local uint8 cache per split; reused only if membership/order AND preprocessing identity match."""

    def __init__(self, cache_dir, config):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = config

    def _identity(self, split) -> dict:
        return {"split": split.name, "ids_sha256": split.ids_sha256, "n": len(split), "preprocessing": preprocessing_identity()}

    def path(self, split):
        key = hashlib.sha256(json.dumps(self._identity(split), sort_keys=True).encode()).hexdigest()[:16]
        return self.dir / f"{split.name}__{key}.npy", self.dir / f"{split.name}__{key}.identity.json"

    def load(self, split, protocol=None, build_if_missing=False, workers=None, log=print) -> np.ndarray:
        arr_path, id_path = self.path(split)
        if arr_path.exists() and id_path.exists():
            ident = json.loads(id_path.read_text())
            if ident["identity"] != self._identity(split):
                raise RuntimeError(f"Cache identity mismatch for {arr_path}; refusing to reuse it.")
            arr = np.load(arr_path, mmap_mode="r")
            assert arr.shape == (len(split), IMAGE_SIZE, IMAGE_SIZE, 3) and arr.dtype == np.uint8
            log(f"[cache] reuse {split.name}: {arr.shape} from {arr_path.name}")
            return arr
        if not build_if_missing:
            raise FileNotFoundError(f"No cache for {split.name} ({arr_path}). Build it with build_if_missing=True.")
        return self._build(split, protocol, arr_path, id_path, workers, log)

    def _build(self, split, protocol, arr_path, id_path, workers, log):
        t0 = time.time()
        n = len(split)
        tmp = arr_path.with_suffix(".tmp.npy")
        arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(n, IMAGE_SIZE, IMAGE_SIZE, 3))
        if split.domain == "synthetic":
            root = Path(self.cfg["paths"]["synthetic_image_root"])
            paths = [str(root / i) for i in split.ids]   # the ID only locates the file
            with ProcessPoolExecutor(max_workers=workers or os.cpu_count()) as ex:
                for i, a in enumerate(ex.map(_load_synthetic, paths, chunksize=32)):
                    arr[i] = a
                    if (i + 1) % 2000 == 0:
                        log(f"[cache] {split.name}: {i + 1}/{n} ({time.time() - t0:.0f}s)")
        else:
            ds = protocol.real_dataset if protocol is not None and hasattr(protocol, "real_dataset") else None
            if ds is None:
                from datasets import load_from_disk
                ds = load_from_disk(self.cfg["paths"]["real_hf_dataset"])
            for i, r in enumerate(split.records):
                arr[i] = prepare_image(ds[r["original_split"]][int(r["original_index"])]["image"])
                if (i + 1) % 500 == 0:
                    log(f"[cache] {split.name}: {i + 1}/{n} ({time.time() - t0:.0f}s)")
        arr.flush()
        del arr
        os.replace(tmp, arr_path)
        id_path.write_text(json.dumps({"identity": self._identity(split), "built_seconds": round(time.time() - t0, 1),
                                       "array_file": arr_path.name}, indent=2))
        log(f"[cache] built {split.name} ({n} images) in {time.time() - t0:.0f}s")
        return np.load(arr_path, mmap_mode="r")

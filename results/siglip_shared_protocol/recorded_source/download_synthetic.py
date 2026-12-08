# /// script
# requires-python = ">=3.12"
# dependencies = ["py7zr>=1,<2", "multivolumefile>=0.2,<1", "certifi>=2025"]
# ///
"""Prepare synthetic metadata and images; reuse existing complete files."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import ssl
import tarfile
from urllib.request import Request, urlopen

import certifi

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "raw_data"
SOURCES_FILE = Path(__file__).with_name("data_sources.json")
EXPECTED_IMAGES = 57665


def file_hash(path, algorithm):
    # Read in blocks so large archive parts do not fill memory.
    result = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def download(url, path, size, checksum, algorithm):
    # Reuse complete files only after checking their expected checksum.
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.stat().st_size == size and file_hash(path, algorithm) == checksum:
            return
        raise ValueError(f"Invalid existing file: {path}. Rename it and rerun.")

    # Preserve partial archive parts so interrupted downloads can resume.
    partial = path.with_name(path.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise ValueError(f"Oversized partial file: {partial}. Rename it and rerun.")
    if offset < size:
        headers = {"User-Agent": "ChartCheck-dataset-setup/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        context = ssl.create_default_context(cafile=certifi.where())
        with urlopen(Request(url, headers=headers), timeout=60, context=context) as response:
            if response.status == 200:
                offset = 0  # A server that ignores Range must not cause appending.
            elif response.status == 206 and offset:
                content_range = response.headers.get("Content-Range", "")
                if not (content_range.startswith(f"bytes {offset}-")
                        and content_range.endswith(f"/{size}")):
                    raise ValueError("Unexpected download range; rerun after checking the server.")
            else:
                raise ValueError(f"Unexpected HTTP status: {response.status}")
            with partial.open("ab" if offset else "wb") as output:
                shutil.copyfileobj(response, output, 1024 * 1024)

    if partial.stat().st_size != size:
        raise ValueError(f"Incomplete file: {partial}. Rerun to resume.")
    if file_hash(partial, algorithm) != checksum:
        raise ValueError(f"Checksum mismatch: {partial}. Rename it and rerun.")
    partial.replace(path)


def prepare_synthetic(project_root=PROJECT_ROOT):
    # Keep raw data local; the repository's .gitignore excludes raw_data/.
    data_root = Path(project_root) / "raw_data"
    folder = data_root / "synthetic"
    archives = data_root / "archives/synthetic"
    sources = json.loads(SOURCES_FILE.read_text())

    # Download only synthetic metadata, preserving original annotations/splits.
    spec = sources["metadata"]["misviz_synth.json"]
    metadata = folder / "misviz_synth.json"
    download(spec["url"], metadata, spec["bytes"], spec["sha256"], "sha256")
    rows = json.loads(metadata.read_text())
    expected = {row["image_path"] for row in rows}
    if len(expected) != EXPECTED_IMAGES:
        raise ValueError("Unexpected synthetic release size; review the metadata.")

    # Existing images are not downloaded again. Decoding checks belong to the audit.
    if all((folder / name).is_file() for name in expected):
        print(f"Synthetic data ready: {len(expected):,} image files already present.")
        return

    archives.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(data_root).free < 22 * 1024**3:
        raise RuntimeError("Allow about 22 GiB free for synthetic download and extraction.")
    for part in sources["synthetic_parts"]:
        print(f"Preparing {part['name']}...", flush=True)
        download(part["url"], archives / part["name"], part["bytes"], part["md5"], "md5")

    # The official split 7z archive contains a nested tar.gz archive.
    import multivolumefile
    import py7zr
    outer = archives / "extracted"
    targets = ["data/misviz_synth/vis_output.tar.gz",
               "data/misviz_synth/misviz_synth.json", "data/LICENSE"]
    nested = outer / targets[0]
    marker = archives / "synthetic_outer_complete.json"
    if not (marker.exists() and nested.exists()
            and nested.stat().st_size == json.loads(marker.read_text())["bytes"]):
        print("Extracting the outer archive...", flush=True)
        # Exclude stale temporary downloads from multivolume globbing.
        for incomplete in archives.glob("data.7z.*.part"):
            incomplete.rename(archives / ("interrupted_" + incomplete.name))
        with multivolumefile.open(str(archives / "data.7z"), "rb") as volumes:
            with py7zr.SevenZipFile(volumes, "r") as archive:
                archive.extract(path=outer, targets=targets)
        marker.write_text(json.dumps({"bytes": nested.stat().st_size}))

    # Confirm that the archive and public metadata refer to the same release.
    embedded = json.loads((outer / targets[1]).read_text())
    if {r["image_path"]: r for r in embedded} != {r["image_path"]: r for r in rows}:
        raise ValueError("Archive and public metadata differ; stop and investigate.")

    print("Extracting synthetic images...", flush=True)
    with tarfile.open(nested, "r|gz") as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if parts and parts[0] == "vis_output":
                parts = parts[1:]
            name = "/".join(parts)
            if not member.isfile() or name not in expected:
                continue
            destination = folder / name
            if not destination.resolve().is_relative_to(folder.resolve()):
                raise ValueError("Unsafe archive path")
            if destination.exists() and destination.stat().st_size == member.size:
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".part")
            with archive.extractfile(member) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output, 1024 * 1024)
            temporary.replace(destination)

    shutil.copy2(outer / "data/LICENSE", folder / "LICENSE")
    missing = sum(not (folder / name).is_file() for name in expected)
    if missing:
        raise RuntimeError(f"{missing} synthetic images missing; rerun setup.")
    print(f"Synthetic data ready: {len(expected):,} image files.")


if __name__ == "__main__":
    prepare_synthetic()

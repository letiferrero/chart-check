"""Build the real charts the website shows: the "Try a chart from our test set"
strip and the "Spot the issue" quiz.

The images are real Misviz charts published on the web by third parties, so
they never enter this repository: this script writes them, with two small
manifests, to a folder that is then copied to Cloud Storage, and the website
serves them under /media/ (frontend/nginx.conf.template). Only the image IDs
below are in Git, as in protocol/.

    PYTHONPATH=src python scripts/site_media.py OUT_FOLDER [--data DIR] [--misviz-json misviz.json]
    gcloud storage rsync OUT_FOLDER gs://chart-check-site-media --recursive

Needs the real data (P.real_images) and the authors' misviz.json for the
source links (https://github.com/UKPLab/acl2026-misviz, data/misviz/misviz.json,
same order as the Hugging Face splits; downloaded when not given).
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np

from chart_check.experiments import analysis as A
from chart_check.experiments import protocol as P
from chart_check.experiments import website as W

MISVIZ_JSON = "https://raw.githubusercontent.com/UKPLab/acl2026-misviz/main/data/misviz/misviz.json"
HF_TO_MISVIZ_SPLIT = {"train": "dev", "validation": "val", "test": "test"}
MAX_SIDE = 1600

# "Try a chart from our test set": real test charts that the website models
# recognise well, at least one per category they can find, and four with no
# annotated issue (the Demo Day selection, without one chart below the
# 480 pixels on the long side, the site's minimum when they were chosen).
EXAMPLES = [
    # The first six are shown at first.
    "real/test/532", "real/test/1259", "real/test/961", "real/test/1082", "real/test/925", "real/test/1753",
    "real/test/1225", "real/test/1343", "real/test/1025", "real/test/1280", "real/test/152",
    "real/test/606", "real/test/966", "real/test/622", "real/test/1219", "real/test/1411", "real/test/1643",
    "real/test/1949", "real/test/1481",
]

# "Spot the issue": real charts (any split) with one annotated issue that
# SigLIP C finds with a high score, plus two with none. Not the most obvious ones.
QUIZ = [
    "real/test/40", "real/train/8", "real/validation/191", "real/test/1043", "real/validation/200",
    "real/validation/28", "real/test/1136", "real/test/97", "real/validation/159", "real/test/722",
    "real/validation/135", "real/test/1744", "real/test/1920",
]


def load_sources(path: str | None) -> dict:
    raw = Path(path).read_text() if path else urllib.request.urlopen(MISVIZ_JSON).read()
    records = json.loads(raw)
    sources = {}
    for hf_split, misviz_split in HF_TO_MISVIZ_SPLIT.items():
        for index, record in enumerate(r for r in records if r["split"] == misviz_split):
            sources[f"real/{hf_split}/{index}"] = record
    return sources


def save(image, path: Path) -> str:
    """The chart on white, at most MAX_SIDE pixels on its long side, as PNG."""
    from PIL import Image

    image = image.convert("RGBA")
    canvas = Image.new("RGBA", image.size, "white")
    canvas.alpha_composite(image)
    image = canvas.convert("RGB")
    if max(image.size) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE))
    image.save(path, optimize=True)
    return path.name


def siglip_answers(labels) -> dict:
    """{image_id: SigLIP C's scaled overall score and top category}, on test and validation."""
    temperatures = W.served_temperatures()["siglip_C"]
    answers = {}
    for split in ["test", "validation"]:
        p = A.predictions(split)["siglip_C"]
        binary = W.sigmoid(W.logit(p["probabilities"][:, 0]) / temperatures["binary"])
        categories = W.sigmoid(W.logit(p["probabilities"][:, 1:]) / temperatures["categories"])
        for i, image_id in enumerate(p["image_ids"]):
            top = int(np.argmax(categories[i]))
            answers[image_id] = {"score": round(float(binary[i]), 3), "category": labels[top],
                                 "categoryScore": round(float(categories[i, top]), 3)}
    return answers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--misviz-json")
    parser.add_argument("--data", help="the real Hugging Face dataset folder (default: raw_data/real/hf_dataset)")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "charts").mkdir(parents=True, exist_ok=True)

    labels = P.labels()
    sources = load_sources(args.misviz_json)
    answers = siglip_answers(labels)
    wanted = set(EXAMPLES) | set(QUIZ)
    raw = P.real_dataset(args.data)
    if raw is None:
        raise SystemExit(f"The real data is not in {args.data or P.REAL_DATA}: download it first.")
    images = {}
    for image_id in wanted:
        _, split, index = image_id.split("/")
        images[image_id] = raw[split][int(index)]["image"]

    def entry(image_id):
        record = sources[image_id]
        name = save(images[image_id], out / "charts" / (image_id.replace("/", "-") + ".png"))
        return {"id": image_id, "file": f"charts/{name}", "labels": record["misleader"],
                "chartType": record["chart_type"], "source": record["image_url"],
                "archive": record.get("wayback_image_url") or None}

    examples = [entry(image_id) for image_id in EXAMPLES]
    quiz = [{**entry(image_id), "model": answers.get(image_id)} for image_id in QUIZ]
    (out / "examples.json").write_text(json.dumps(examples, indent=1))
    (out / "quiz.json").write_text(json.dumps(quiz, indent=1))
    print(f"wrote {len(examples)} examples and {len(quiz)} quiz charts to {out}")


if __name__ == "__main__":
    main()

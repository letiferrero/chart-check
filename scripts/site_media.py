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

# "Try a chart from our test set": ten real test charts of varied chart types
# (bar, pie, line, other), covering eight issue types plus one chart with no
# annotated issue. For that one, every category score in the "All 12 category
# scores" panel is low as well (SigLIP's category head, trained only on
# misleading charts, often scores clean charts high, which looks contradictory).
# On each, SigLIP C (the default) gives the right answer and the right
# category, and no score the website shows, for any of the three models, is
# above 0.95 (temperature-scaled), so the examples never look overconfident.
EXAMPLES = [
    "real/test/1180",   # truncated axis, pictogram
    "real/test/338",    # 3d, pie chart
    "real/test/317",    # inconsistent tick intervals, timeline
    "real/test/1285",   # inappropriate use of pie chart
    "real/test/1025",   # inappropriate use of line chart
    "real/test/1280",   # inconsistent binning size, bar chart
    "real/test/1009",   # misrepresentation, gauges
    "real/test/97",     # misrepresentation, bubble chart
    "real/test/122",    # dual axis, bars and a line (also in the quiz)
    "real/test/2028",   # no issue, diverging bar chart; every category score low too
]

# "Spot the issue": 50 real test and validation charts (the model never trained
# on them) with exactly one annotated issue, or none, at least 480 pixels on
# their long side. Every issue type is there; each game draws eight at random
# (frontend/public/js/spot.js). Mostly charts SigLIP C gets right (the decision,
# and the top category when misleading): it is right on 45 of the 50. The five
# it gets wrong are marked. Types where it is never or rarely right have only one
# or two charts. real/test/1280 is also an example: it is the only binning chart
# the model gets right.
QUIZ = [
    # misrepresentation
    "real/test/1391", "real/test/781", "real/validation/118", "real/validation/90",
    # 3d
    "real/test/162", "real/validation/99", "real/test/908", "real/validation/151",
    # truncated axis (model wrong: real/test/1241)
    "real/test/131", "real/validation/29", "real/validation/8", "real/validation/216", "real/test/1241",
    # inappropriate use of pie chart (model wrong: real/test/754)
    "real/test/925", "real/validation/15", "real/test/1064", "real/validation/161", "real/test/754",
    # inconsistent tick intervals
    "real/validation/48", "real/validation/100", "real/test/1088", "real/test/152",
    # dual axis
    "real/validation/38", "real/test/122", "real/test/186", "real/test/86",
    # inappropriate use of line chart
    "real/validation/223", "real/test/1136", "real/validation/5", "real/validation/178",
    # discretized continuous variable
    "real/validation/28", "real/validation/27", "real/validation/39", "real/test/1265",
    # inconsistent binning size
    "real/test/1280",
    # inappropriate item order (model wrong: real/validation/23)
    "real/test/18", "real/validation/23",
    # inappropriate axis range (model wrong: real/test/73)
    "real/test/73",
    # inverted axis (model wrong: real/test/1178)
    "real/test/1178",
    # no issue
    "real/test/1910", "real/validation/311", "real/validation/334", "real/test/1528",
    "real/validation/360", "real/test/1626", "real/validation/393", "real/test/1922",
    "real/validation/387", "real/test/2016", "real/validation/358",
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
    # A sentence about each quiz chart itself, written by hand after looking at it.
    notes = json.loads((Path(__file__).parent / "quiz_notes.json").read_text(encoding="utf-8"))
    quiz = [{**entry(image_id), "model": answers.get(image_id), "note": notes.get(image_id)}
            for image_id in QUIZ]
    (out / "examples.json").write_text(json.dumps(examples, indent=1))
    (out / "quiz.json").write_text(json.dumps(quiz, indent=1))
    print(f"wrote {len(examples)} examples and {len(quiz)} quiz charts to {out}")


if __name__ == "__main__":
    main()

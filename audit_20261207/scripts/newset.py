"""Labels of the new charts, assigned by looking at each image before any prediction."""
import json
from common import ROOT, OUT

D = ROOT / "audit_20261207" / "new_images"
# file: (label 1 = misleading, category, reason)
SET = {
    "eu_biden.png": (1, "truncated axis", "bar axis starts at 2,000"),
    "fd_bush.png": (1, "truncated axis", "bar axis starts at 34%"),
    "ff_bad_2.jpg": (1, "misrepresentation", "17% bar drawn far taller than 17/26 of the 26% bar"),
    "ff_gateshead.png": (1, "misrepresentation", "election leaflet, bar heights not proportional (Full Fact)"),
    "ff_suffolk.png": (1, "misrepresentation", "election leaflet bar chart criticised by Full Fact"),
    "ff_bad_11.png": (1, "3d", "thick tilted pie"),
    "ff_bad_1_0.png": (1, "inappropriate use of pie chart", "multiple-answer percentages (over 100%) as a 3D pie"),
    "vg_17.png": (1, "inappropriate use of pie chart", "counts of five schools shown as parts of a whole"),
    "vg_19.png": (1, "misrepresentation", "gauge needles exaggerate small score differences"),
    "vg_5.png": (1, "truncated axis", "benchmark bars start at 93.8"),
    "vg_6.png": (1, "truncated axis", "bar axis starts at 6%"),
    "vg_7.png": (1, "truncated axis", "calorie bars start at 590"),
    "vg_8.png": (1, "inappropriate axis range", "-10 to 110 F range flattens the temperature trend"),
    "nasa_temp.png": (0, "", "line chart of anomalies, labelled axes"),
    "noaa_co2.png": (0, "", "line chart, labelled axes; non-zero baseline is fine for lines"),
    "owid_co2.png": (0, "", "line chart from zero"),
    "owid_life.png": (0, "", "line chart from zero"),
    "owid_pop.png": (0, "", "sorted bars with value labels"),
    "vg_12.png": (0, "", "UK debt, axis from zero"),
    "vg_14.png": (0, "", "stock price line chart, usual non-zero axis"),
    "vg_9.png": (0, "", "temperature line chart, sensible range"),
    "wc_ep2004.png": (0, "", "grouped bars from zero"),
    "wc_trumpclaims.png": (0, "", "two bar panels from zero, labelled"),
    "ff_yougov.png": (0, "", "dot plot with intervals, axis from zero"),
    "vg_2.png": (0, "", "redrawn court poll, bars from zero"),
    "vg_4.png": (0, "", "redrawn tax chart, bars from zero"),
}

if __name__ == "__main__":
    urls = json.loads((D / "urls.json").read_text())
    rows = [{"id": f, "path": str(D / f), "y": y, "category": c, "reason": r, "url": urls[f]} for f, (y, c, r) in SET.items()]
    json.dump(rows, open(OUT / "new_list.json", "w"), indent=1)
    print(len(rows), "images,", sum(r["y"] for r in rows), "misleading")

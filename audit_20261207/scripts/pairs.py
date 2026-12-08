"""Controlled pairs: identical data and style, only the y-axis start changes."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT, OUT
D = ROOT / "audit_20261207" / "counterfactual"
DATA = [("Monthly sales (units)", ["Jan", "Feb", "Mar", "Apr"], [512, 528, 541, 560], 500),
        ("Test score by school", ["North", "South", "East"], [81, 84, 88], 78),
        ("Unemployment rate (%)", ["2021", "2022", "2023"], [7.9, 8.1, 8.6], 7.6),
        ("Customer satisfaction (%)", ["Our brand", "Brand B", "Brand C"], [92, 88, 86], 84),
        ("Average rent (EUR)", ["2020", "2021", "2022", "2023", "2024"], [905, 930, 962, 990, 1015], 890),
        ("Votes (thousands)", ["Party A", "Party B"], [412, 389], 370)]
STYLES = ["default", "ggplot", "dark_background"]
items = []
for k, (title, x, y, start) in enumerate(DATA):
    for style in STYLES:
        for truncated in (0, 1):
            with plt.style.context(style):
                fig, ax = plt.subplots(figsize=(8, 5), dpi=110)
                bars = ax.bar(x, y, color="#4472c4")
                ax.bar_label(bars)
                ax.set_title(title)
                ax.set_ylim(start if truncated else 0, max(y) * (1.02 if truncated else 1.15))
                name = f"pair{k}_{style}_{'trunc' if truncated else 'zero'}.png"
                fig.savefig(D / name); plt.close(fig)
            items.append({"id": name, "path": str(D / name), "y": truncated})
json.dump(items, open(OUT / "pairs_list.json", "w"))

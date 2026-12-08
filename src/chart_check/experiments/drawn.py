"""Bar charts drawn on the fly, each in two versions: value axis from zero, and truncated.

The same data, colours and size; only the start of the value axis differs. Used to
check whether a model (or the website's OCR axis check) reacts to a truncated axis.
"""
from __future__ import annotations

import io

# (values, start of the truncated axis); each drawn in three matplotlib styles: 18 pairs.
DATA = [([512, 528, 541, 560], 500), ([81, 84, 88], 78), ([7.9, 8.1, 8.6], 7.6),
        ([92, 88, 86], 84), ([905, 930, 962, 990, 1015], 890), ([412, 389], 370)]
STYLES = ["default", "ggplot", "dark_background"]


def bar_chart(values, start, style="default"):
    """A PNG bar chart (PIL image) whose value axis starts at `start`."""
    import matplotlib.pyplot as plt
    from PIL import Image

    # start from the matplotlib defaults, so the charts do not depend on the caller's style
    with plt.style.context(["default", style]):
        figure, ax = plt.subplots(figsize=(8, 5), dpi=110)
        ax.bar([str(i) for i in range(len(values))], values, color="#4472c4")
        ax.set_ylim(start, max(values) * (1.02 if start else 1.15))
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png")
        plt.close(figure)
    buffer.seek(0)
    image = Image.open(buffer)
    image.load()
    return image


def pairs():
    """[(name, truncated image, from-zero image)] for the 18 pairs."""
    out = []
    for n, (values, start) in enumerate(DATA):
        for style in STYLES:
            out.append((f"data {n} / {style}", bar_chart(values, start, style), bar_chart(values, 0, style)))
    return out

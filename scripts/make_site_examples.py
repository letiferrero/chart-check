"""Draw the example charts of the website's "Try an example" strip.

They are drawn here, with invented data, so the site does not publish any
chart from the datasets. Each one shows one design issue, except the clean
ones. Writes PNGs to frontend/public/examples/ (or to the folder given).

    python scripts/make_site_examples.py [folder]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "frontend" / "public" / "examples"
BLUE, ORANGE, GREY = "#2f6db5", "#e07b39", "#555555"
plt.rcParams.update({"font.size": 13, "axes.titlesize": 16, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def save(figure, name):
    OUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / f"{name}.png", dpi=110, facecolor="white")
    plt.close(figure)
    print("wrote", OUT / f"{name}.png")


def source(figure, text="Source: invented data for illustration"):
    figure.text(0.01, 0.01, text, fontsize=9, color=GREY)


def truncated_axis():
    figure, ax = plt.subplots(figsize=(8, 5))
    parties = ["Party A", "Party B", "Party C", "Party D"]
    values = [31.2, 32.0, 32.9, 31.6]
    ax.bar(parties, values, color=[BLUE, BLUE, ORANGE, BLUE], width=0.6)
    ax.set_ylim(30.5, 33.2)
    ax.set_ylabel("Vote share (%)")
    ax.set_title("Election poll: Party C pulls ahead")
    for x, v in enumerate(values):
        ax.text(x, v + 0.05, f"{v}%", ha="center", fontsize=12)
    source(figure)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    save(figure, "truncated-axis")


def dual_axis():
    figure, ax = plt.subplots(figsize=(8, 5))
    years = np.arange(2015, 2025)
    ax.bar(years, [12, 13, 13.5, 14, 15, 15.2, 16, 17, 17.5, 18], color=BLUE)
    ax.set_ylim(10, 19)
    ax.set_ylabel("Revenue (billion $)", color=BLUE)
    other = ax.twinx()
    other.plot(years, [2, 5, 9, 14, 22, 30, 41, 50, 62, 75], color=ORANGE, linewidth=3, marker="o")
    other.set_ylabel("Users (millions)", color=ORANGE)
    other.spines["right"].set_visible(True)
    ax.set_title("Revenue and users of an app")
    source(figure)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    save(figure, "dual-axis")


def three_d():
    figure = plt.figure(figsize=(8, 5.5))
    ax = figure.add_subplot(projection="3d")
    brands = ["Alpha", "Beta", "Gamma", "Delta"]
    shares = [28, 25, 24, 23]
    colors = [ORANGE, BLUE, BLUE, BLUE]
    for i, (share, color) in enumerate(zip(shares, colors)):
        ax.bar3d(i, 0, 0, 0.6, 0.6, share, color=color, shade=True)
    ax.set_xticks(np.arange(4) + 0.3)
    ax.set_xticklabels(brands)
    ax.set_yticks([])
    ax.set_zlabel("Market share (%)")
    ax.view_init(elev=22, azim=-62)
    ax.set_title("Smartphone market share 2024", fontweight="bold", fontsize=16)
    source(figure)
    save(figure, "3d-bars")


def pie_over_100():
    figure, ax = plt.subplots(figsize=(7, 5.5))
    ax.pie([70, 55, 40], labels=["Email 70%", "Phone 55%", "Chat 40%"], colors=[BLUE, ORANGE, "#6aa84f"],
           startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 2}, textprops={"fontsize": 13})
    ax.set_title("How customers contact us (%)")
    source(figure)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    save(figure, "pie-over-100")


def clean_bars():
    figure, ax = plt.subplots(figsize=(8, 5))
    fruits = ["Apples", "Bananas", "Oranges", "Pears", "Grapes"]
    tons = [42, 35, 28, 17, 12]
    ax.bar(fruits, tons, color=BLUE, width=0.6)
    ax.set_ylim(0, 50)
    ax.set_ylabel("Sold (tonnes)")
    ax.set_title("Fruit sold at the market in 2024")
    for x, v in enumerate(tons):
        ax.text(x, v + 0.8, str(v), ha="center", fontsize=12)
    ax.yaxis.grid(True, color="#dddddd")
    ax.set_axisbelow(True)
    source(figure)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    save(figure, "clean-bars")


def clean_line():
    figure, ax = plt.subplots(figsize=(8, 5))
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    temperature = [3, 5, 9, 13, 17, 21, 24, 23, 19, 14, 8, 4]
    ax.plot(months, temperature, color=BLUE, linewidth=3, marker="o")
    ax.set_ylim(0, 30)
    ax.set_ylabel("Average temperature (°C)")
    ax.set_title("Average monthly temperature")
    ax.yaxis.grid(True, color="#dddddd")
    ax.set_axisbelow(True)
    source(figure)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    save(figure, "clean-line")


if __name__ == "__main__":
    for draw in [truncated_axis, three_d, dual_axis, pie_over_100, clean_bars, clean_line]:
        draw()

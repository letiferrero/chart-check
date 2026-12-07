"""Draws hard negatives for the chart gate: data tables and pages of text.

Both are drawn with matplotlib's object-oriented API (a Figure on an Agg
canvas), so drawing is thread-safe and never opens a window. Every look is
chosen from a seed (the table or page id), so the same id always gives the
same picture.
"""

from __future__ import annotations

import csv
import io
import random
import textwrap
import warnings
from functools import lru_cache
from pathlib import Path

from PIL import Image

# Fonts tried in this order; only the ones installed are used. DejaVu and
# STIX ship with matplotlib, so there is always at least one of each kind.
PREFERRED_FONTS = (
    "DejaVu Sans", "DejaVu Serif", "DejaVu Sans Mono", "STIXGeneral",
    "Liberation Sans", "Liberation Serif", "Liberation Mono",
    "Nimbus Sans", "Nimbus Roman", "Noto Sans", "Noto Serif",
)
MONOSPACE = {"DejaVu Sans Mono", "Liberation Mono"}

# Header colours of the "styled" tables: muted, like spreadsheets and reports.
HEADER_COLOURS = ("#dfe7f2", "#e8e8e8", "#2f4b7c", "#f2e6d9", "#d9ead3", "#333333", "#fff2cc")
PAGE_COLOURS = ("white", "white", "white", "#fbfaf6", "#f4f4f4")

FALLBACK_WORDS = (
    "population growth share income energy emissions country region year total average rate "
    "deaths cases production consumption prices index annual change percent life expectancy "
    "education health spending trade exports imports water access survey report data source"
).split()


@lru_cache(maxsize=1)
def available_fonts() -> tuple[str, ...]:
    """Return the preferred fonts that matplotlib can find on this machine."""
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    return tuple(name for name in PREFERRED_FONTS if name in installed) or ("DejaVu Sans",)


def figure_to_image(figure, dpi: int, pad: float, background: str) -> Image.Image:
    """Render a matplotlib Figure to an RGB PIL image, cropped to its content.

    Args:
        figure: A matplotlib.figure.Figure.
        dpi: Resolution of the rendering.
        pad: Inches of margin kept around the content.
        background: Page colour.

    Returns:
        An RGB image.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    # Attaching an Agg canvas lets savefig work without pyplot's global state.
    FigureCanvasAgg(figure)
    buffer = io.BytesIO()
    with warnings.catch_warnings():
        # Some tables hold Arabic, Chinese... text that the fonts lack: those
        # letters are drawn as boxes, which still looks like a table. Silence
        # the one warning per missing letter.
        warnings.filterwarnings("ignore", message="Glyph .* missing from")
        # bbox_inches="tight" crops to the drawing, like a screenshot of a table.
        figure.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", pad_inches=pad, facecolor=background)
    buffer.seek(0)
    with Image.open(buffer) as image:
        return image.convert("RGB")


def _format_cell(value: str, decimals: int, thousands: bool) -> str:
    """Format one cell like a report would: numbers rounded, long text cut."""
    text = value.strip()
    try:
        number = float(text.replace(",", ""))
    except ValueError:
        return text if len(text) <= 22 else text[:21] + "…"
    if number.is_integer() and abs(number) < 1e15:
        # Separators only from 10,000 up: years stay "2015", not "2,015".
        return f"{int(number):,}" if thousands and abs(number) >= 10_000 else str(int(number))
    return f"{number:,.{decimals}f}" if thousands else f"{number:.{decimals}f}"


def read_table(path: str | Path, seed: str, max_columns: int = 6, max_rows: int = 22) -> tuple[list[str], list[list[str]]]:
    """Read a CSV data table and pick the part that will be drawn.

    Wide tables (the choropleth ones have ~170 columns) keep their first
    column and a few others; long tables keep a block of rows.

    Args:
        path: The CSV file.
        seed: Chooses columns, rows and number formats.
        max_columns: The most columns drawn.
        max_rows: The most rows drawn.

    Returns:
        (header, rows) as strings.

    Raises:
        ValueError: When the file has no header or no rows.
    """
    rng = random.Random(f"read:{seed}")
    with open(path, newline="", encoding="utf-8", errors="replace") as file:
        reader = csv.reader(file)
        header = next(reader, None)
        # 400 rows are enough to choose a block from; the rest is not read.
        rows = [row for _, row in zip(range(400), reader) if len(row) == len(header or [])]
    if not header or not rows:
        raise ValueError("empty table")

    # Columns: the first one (usually the labels) plus a random few.
    n_columns = min(len(header), rng.randint(2, max_columns))
    others = sorted(rng.sample(range(1, len(header)), n_columns - 1)) if len(header) > 1 else []
    columns = [0, *others]
    # Rows: a contiguous block, as a table in a report would show.
    n_rows = min(len(rows), rng.randint(3, max_rows))
    start = rng.randint(0, len(rows) - n_rows)
    decimals, thousands = rng.choice((0, 1, 2, 2, 3)), rng.random() < 0.5
    picked = [[_format_cell(row[column], decimals, thousands) for column in columns]
              for row in rows[start:start + n_rows]]
    names = [header[column].strip()[:28] or f"Column {index + 1}" for index, column in enumerate(columns)]
    return names, picked


def draw_table(header: list[str], rows: list[list[str]], seed: str) -> Image.Image:
    """Draw a table as a picture, in a look chosen from the seed.

    Looks: a full grid, horizontal rules only, no lines at all, or a
    monospace text table; with or without a coloured header, zebra stripes,
    a caption, and with one of the installed fonts.

    Args:
        header: Column names.
        rows: Cell texts, one list per row.
        seed: Chooses the look.

    Returns:
        An RGB image of the table.
    """
    from matplotlib.figure import Figure

    rng = random.Random(f"table:{seed}")
    font = rng.choice(available_fonts())
    size = rng.uniform(7.5, 13)
    style = rng.choice(("grid", "grid", "rules", "rules", "plain", "text"))
    background = rng.choice(PAGE_COLOURS)
    n_rows, n_columns = len(rows) + 1, len(header)
    widths = [max(len(header[c]), *(len(row[c]) for row in rows)) for c in range(n_columns)]
    caption = None
    if rng.random() < 0.4:
        # A caption above the table, as in reports ("Table 3: ...").
        caption = f"Table {rng.randint(1, 12)}: {header[-1]} by {header[0].lower()}"

    # Figure size from the text size; the crop to content fixes the margins.
    row_height = size * rng.uniform(1.6, 2.4) / 72
    width = max(2.5, (sum(widths) + 3 * n_columns) * size * 0.6 / 72)
    height = n_rows * row_height
    top = 0.0 if caption is None else 2.2 * size / 72
    figure = Figure(figsize=(width, height + top))
    # The table fills the axes; the caption gets the band above it.
    axes = figure.add_axes((0, 0, 1, height / (height + top)))
    axes.set_axis_off()
    if caption:
        figure.text(0, 1, caption, family=font, fontsize=size * 1.1, va="top", ha="left",
                    fontweight=rng.choice(("normal", "bold")))

    if style == "text":
        # A monospace table typed in a terminal or a plain-text report.
        mono = rng.choice([name for name in available_fonts() if name in MONOSPACE] or ["DejaVu Sans Mono"])
        line = lambda cells: "  ".join(  # noqa: E731 - a one-line formatter
            cell.rjust(w) if i else cell.ljust(w) for i, (cell, w) in enumerate(zip(cells, widths)))
        rule = "-" * (sum(widths) + 2 * (n_columns - 1))
        text = "\n".join([line(header), rule, *map(line, rows)])
        axes.text(0, 1, text, family=mono, fontsize=size, va="top", ha="left", transform=axes.transAxes)
    else:
        edges = {"grid": "closed", "rules": "horizontal", "plain": "open"}[style]
        # bbox = the whole axes: every row gets the same height, no overlap with the caption.
        table = axes.table(cellText=rows, colLabels=header, bbox=(0, 0, 1, 1), edges=edges,
                           cellLoc=rng.choice(("center", "right", "left")),
                           colWidths=[w / sum(widths) for w in widths])
        table.auto_set_font_size(False)
        table.set_fontsize(size)
        header_colour = rng.choice((*HEADER_COLOURS, None))
        stripes = rng.random() < 0.4
        dark = header_colour in {"#2f4b7c", "#333333"}
        line_colour = rng.choice(("#000000", "#888888", "#bbbbbb"))
        for (row, _), cell in table.get_celld().items():
            cell.get_text().set_fontfamily(font)
            cell.set_facecolor(background)
            cell.set_edgecolor(line_colour)
            if row == 0:
                cell.get_text().set_fontweight("bold")
                if header_colour:
                    cell.set_facecolor(header_colour)
                    cell.get_text().set_color("white" if dark else "black")
            elif stripes and row % 2 == 0:
                cell.set_facecolor("#f0f0f0")
    return figure_to_image(figure, dpi=rng.choice((100, 120, 150)), pad=rng.uniform(0.05, 0.4), background=background)


def vocabulary(tables_dir: str | Path | None, n_tables: int = 300) -> list[str]:
    """Collect words from the data tables' headers and first columns.

    Args:
        tables_dir: Folder of CSV tables; None (or missing) gives a built-in list.
        n_tables: How many tables to read words from.

    Returns:
        A sorted list of distinct words.
    """
    words: set[str] = set()
    folder = Path(tables_dir) if tables_dir else None
    if folder and folder.is_dir():
        files = sorted(folder.glob("*.csv"))
        # An even spread over the (alphabetical) chart families.
        for path in files[:: max(1, len(files) // n_tables)][:n_tables]:
            with open(path, newline="", encoding="utf-8", errors="replace") as file:
                reader = csv.reader(file)
                header = next(reader, [])
                labels = [row[0] for _, row in zip(range(30), reader) if row]
            for text in [*header, *labels]:
                words.update(word.strip("()[],.:;\"'").lower() for word in text.split())
    words = {word for word in words if word.isalpha() and 2 <= len(word) <= 14}
    return sorted(words) if len(words) >= 50 else sorted(set(FALLBACK_WORDS))


def _sentence(words: list[str], rng: random.Random) -> str:
    """A pseudo-sentence of 6-18 words, capitalised and ended with a full stop."""
    picked = [rng.choice(words) for _ in range(rng.randint(6, 18))]
    return " ".join(picked).capitalize() + "."


def draw_text_page(words: list[str], seed: str) -> Image.Image:
    """Draw a page of plain text: a heading and a few paragraphs.

    Args:
        words: Vocabulary to build pseudo-sentences from.
        seed: Chooses the text and the look (font, size, columns, page shape).

    Returns:
        An RGB image of the page.
    """
    from matplotlib.figure import Figure

    rng = random.Random(f"page:{seed}")
    font = rng.choice(available_fonts())
    size = rng.uniform(8, 14)
    background = rng.choice(PAGE_COLOURS)
    # Portrait pages (documents) and landscape ones (slides, screenshots).
    width, height = rng.choice(((6.0, 8.0), (8.0, 4.5), (7.0, 5.0), (5.0, 7.0)))
    figure = Figure(figsize=(width, height))
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set_axis_off()

    # Characters per line from the column width and the font size.
    columns = 2 if width > 6.5 and rng.random() < 0.4 else 1
    chars = max(20, int(width / columns * 72 / (size * 0.55)) - 4)
    heading = " ".join(rng.choice(words) for _ in range(rng.randint(2, 6))).title()
    paragraphs = [" ".join(_sentence(words, rng) for _ in range(rng.randint(2, 5))) for _ in range(rng.randint(2, 6))]
    wrapped = ["\n".join(textwrap.wrap(paragraph, chars)) for paragraph in paragraphs]

    axes.text(0.04, 0.97, heading, family=font, fontsize=size * 1.5, fontweight="bold", va="top", ha="left")
    if columns == 1:
        axes.text(0.04, 0.88, "\n\n".join(wrapped), family=font, fontsize=size, va="top", ha="left", linespacing=1.4)
    else:
        half = (len(wrapped) + 1) // 2
        for index, chunk in enumerate((wrapped[:half], wrapped[half:])):
            axes.text(0.04 + 0.48 * index, 0.88, "\n\n".join(chunk), family=font, fontsize=size,
                      va="top", ha="left", linespacing=1.4)
    return figure_to_image(figure, dpi=rng.choice((80, 100, 120)), pad=rng.uniform(0.1, 0.5), background=background)

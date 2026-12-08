"""Rule-based check for a truncated value axis on bar charts. No training.

Tesseract reads the numbers in the image. Numbers stacked in one column at the
same distance from each other, with values growing upward in a straight line,
are taken as the value axis. A bar chart whose value axis does not reach zero
(its lowest tick is above 0 and zero would sit well below it) gets flagged.

It is deliberately cautious: anything it cannot read cleanly (fewer than three
ticks, uneven steps, a log scale, negative values) gives "unknown", never a
warning. The rules and limits were set on the real validation charts only,
then measured once on test (docs/axis_check.md).
"""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps

# Values below are tuned on the 146 validation bar charts, never on test.
OCR_LONG_SIDE = 2000      # the image is resized so OCR sees text at a usable size
MIN_TICKS = 3             # fewer numbers in a column are not an axis
MAX_STEP_SPREAD = 0.25    # tick spacing may vary by this share of the median step
MAX_FIT_ERROR = 0.12      # distance from the straight line, in steps
COLUMN_TOLERANCE = 0.02   # numbers of one column end within this share of the width
BASELINE_STEPS_BELOW = 1.5  # bars may stand at most this far below the lowest tick read

NUMBER = re.compile(r"^[-−–]?[$€£]?[-−–]?\d{1,3}(?:[,.]\d{3})*(?:[.,]\d+)?[%kKmMbB]?$|^[-−–]?[$€£]?\d+(?:[.,]\d+)?[%kKmMbB]?$")


@dataclass
class Token:
    text: str
    value: float
    left: float
    right: float
    top: float
    bottom: float

    @property
    def y(self) -> float:
        return (self.top + self.bottom) / 2


@dataclass
class AxisResult:
    status: str                    # "truncated", "from_zero" or "unknown"
    reason: str
    ticks: list[float] = field(default_factory=list)
    lowest_tick: float | None = None

    def as_dict(self) -> dict:
        return {"status": self.status, "reason": self.reason,
                "ticks": self.ticks, "lowest_tick": self.lowest_tick}


def available() -> bool:
    return shutil.which("tesseract") is not None


def parse_number(text: str) -> float | None:
    text = text.strip().strip("()[]:;").replace("−", "-").replace("–", "-")
    if not text or not NUMBER.match(text):
        return None
    multiplier = {"k": 1e3, "m": 1e6, "b": 1e9}.get(text[-1].lower(), 1.0)
    core = re.sub(r"[$€£%kKmMbB]", "", text)
    negative = core.startswith("-")
    core = core.lstrip("-")
    # 1,000 / 1.000 are thousands; 2.5 / 2,5 are decimals.
    if re.fullmatch(r"\d{1,3}([,.]\d{3})+", core):
        core = re.sub(r"[,.]", "", core)
    else:
        core = core.replace(",", ".")
    try:
        value = float(core) * multiplier
    except ValueError:
        return None
    return -value if negative else value


def ocr_tokens(image: Image.Image, timeout: float = 20.0) -> list[Token]:
    """Numbers Tesseract finds anywhere in the image, in the original pixels."""
    rgba = image.convert("RGBA")
    rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    gray = ImageOps.grayscale(rgb)
    # Light text on a dark background reads better inverted.
    if np.asarray(gray).mean() < 110:
        gray = ImageOps.invert(gray)
    scale = OCR_LONG_SIDE / max(gray.size)
    if scale > 1.0:
        gray = gray.resize((round(gray.width * scale), round(gray.height * scale)), Image.LANCZOS)
    else:
        scale = 1.0
    from io import BytesIO
    buffer = BytesIO()
    gray.save(buffer, format="PNG")
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "--psm", "11", "-l", "eng", "tsv"],
        input=buffer.getvalue(), capture_output=True, timeout=timeout, check=True,
    )
    tokens = []
    for line in result.stdout.decode("utf-8", "replace").splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 12 or not parts[11].strip():
            continue
        try:
            conf = float(parts[10])
        except ValueError:
            continue
        if conf < 30:
            continue
        value = parse_number(parts[11])
        if value is None:
            continue
        left, top, width, height = (int(parts[i]) / scale for i in (6, 7, 8, 9))
        tokens.append(Token(parts[11], value, left, left + width, top, top + height))
    return tokens


def _columns(tokens: list[Token], width: float) -> list[list[Token]]:
    """Groups of numbers whose right edges line up, top to bottom."""
    tolerance = COLUMN_TOLERANCE * width
    groups: list[list[Token]] = []
    for token in sorted(tokens, key=lambda t: t.right):
        for group in groups:
            if abs(np.median([t.right for t in group]) - token.right) <= tolerance:
                group.append(token)
                break
        else:
            groups.append([token])
    return [sorted(g, key=lambda t: t.y) for g in groups if len(g) >= MIN_TICKS]


def _as_axis(column: list[Token]) -> tuple[list[Token], float, float] | None:
    """The column as a linear axis (values grow upward), or None.

    Robust to OCR slips: numbers off the line (4.15 read as 415) are dropped,
    and ticks that were not read at all may be missing. Returns the ticks kept,
    top to bottom, the value per pixel (negative: y grows downward) and the
    value at y = 0.
    """
    ticks = []
    for token in column:                     # one number per height
        if ticks and abs(token.y - ticks[-1].y) < 0.5 * (token.bottom - token.top):
            continue
        ticks.append(token)
    if len(ticks) < MIN_TICKS:
        return None
    ys = np.array([t.y for t in ticks])
    values = np.array([t.value for t in ticks])
    slopes = [(values[i] - values[j]) / (ys[i] - ys[j])
              for i in range(len(ticks)) for j in range(i + 1, len(ticks)) if ys[i] != ys[j]]
    slope = float(np.median(slopes))
    if slope >= 0:
        return None                          # values must grow upward
    intercept = float(np.median(values - slope * ys))
    value_steps = np.abs(np.diff(values))
    value_step = float(np.median(value_steps[value_steps > 0])) if np.any(value_steps > 0) else 0.0
    if value_step <= 0:
        return None
    keep = np.abs(values - (slope * ys + intercept)) <= MAX_FIT_ERROR * value_step
    if keep.sum() < MIN_TICKS or (keep.sum() < len(ticks) and keep.sum() < MIN_TICKS + 1):
        return None                          # dropping a misread needs one more good tick
    ticks = [t for t, k in zip(ticks, keep) if k]
    ys, values = ys[keep], values[keep]
    # Even spacing: every gap is a whole number of steps (a tick may be unread).
    step_px = value_step / -slope
    gaps = np.diff(ys) / step_px
    if np.any(gaps < 0.5) or np.max(np.abs(gaps - np.round(gaps))) > MAX_STEP_SPREAD:
        return None
    if _looks_like_years(values):
        return None
    # Tick labels are multiples of their step (80, 70, 60; 7.6, 7.8, 8.0).
    # 88, 78, 68 are a "0" read as "8": not trusted.
    multiples = values / value_step
    if np.max(np.abs(multiples - np.round(multiples))) > 0.05:
        return None
    slope, intercept = np.polyfit(ys, values, 1)
    return ticks, float(slope), float(intercept)


def _looks_like_years(values) -> bool:
    values = np.asarray(values)
    return bool(np.all(np.round(values) == values) and np.all((values >= 1800) & (values <= 2100)))


def find_value_axis(tokens: list[Token], width: float):
    """The leftmost readable value axis (a right-hand axis if none on the left)."""
    axes = [axis for column in _columns(tokens, width) if (axis := _as_axis(column))]
    if not axes:
        return None
    return min(axes, key=lambda axis: axis[0][0].right)


def find_bar_baseline(image: Image.Image, axis_left: float, axis_right: float,
                      y_top: float, y_hint: float, step_px: float) -> float | None:
    """The y of the line the bars stand on, beside the axis, or None if no bars.

    The bars are looked for right of the axis, then left of it (an axis on the
    right, or the bottom axis of horizontal bars once turned).

    A bar is a block of one colour, taller than a third of a tick step, that
    stops on a row. Bars are at least two such blocks, each wider than 2% of
    the plot, ending on the same row. Text is too narrow, grid lines too thin,
    and a plain margin is a single block, so none of them counts.
    """
    rgba = image.convert("RGBA")
    rgb = np.asarray(Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB"))
    height, width = rgb.shape[:2]
    right = rgb[:, int(min(max(axis_right + 4, 0), width - 1)):]
    left = rgb[:, :int(max(axis_left - 4, 0))]
    for side in (right, left):
        if side.shape[1] >= 20:
            baseline = _baseline_in(side, y_top, y_hint, step_px)
            if baseline is not None:
                return baseline
    return None


def _baseline_in(rgb: np.ndarray, y_top: float, y_hint: float, step_px: float) -> float | None:
    height = rgb.shape[0]
    q = (rgb // 32).astype(np.int32)
    colour = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    k = max(int(step_px / 3), 3)
    # The background (the most common colour) is never a bar: between the
    # bars it ends on every grid line.
    values, counts = np.unique(colour, return_counts=True)
    background = values[np.argmax(counts)]
    lo = int(max(y_top, 1))
    # A truncated axis has its bars on the lowest tick; an unread 0 label is
    # one step below it. Further down is not this axis's baseline.
    hi = int(min(y_hint + BASELINE_STEPS_BELOW * step_px, height - 2))
    if hi <= lo:
        return None
    # run[r]: how many rows the colour at r has lasted going down.
    run = np.ones_like(colour)
    for r in range(1, hi + 1):
        same = colour[r] == colour[r - 1]
        run[r] = np.where(same, run[r - 1] + 1, 1)
    min_width = max(int(0.02 * colour.shape[1]), 4)
    counts = {}
    for r in range(lo, hi):
        ends = (run[r] >= k) & (colour[r + 1] != colour[r]) & (colour[r] != background)
        # a segment: neighbouring pixels of the same colour that all end here
        edges = np.flatnonzero(np.diff(np.concatenate([[0], ends.astype(np.int8), [0]])))
        counts[r] = sum(1 for start, stop in zip(edges[::2], edges[1::2]) if stop - start >= min_width)
    best = max(counts.values(), default=0)
    if best < 2:
        return None
    # The bars stand on the LOWEST such row: rows above it are the joins of
    # stacked bars or pictures drawn on the bars.
    return float(max(r for r, count in counts.items() if count >= max(2, (best + 1) // 2)))


def _check_frame(image: Image.Image, tokens: list[Token]) -> AxisResult:
    axis = find_value_axis(tokens, image.width)
    if axis is None:
        return AxisResult("unknown", "No evenly spaced numeric value axis could be read.")
    ticks, slope, intercept = axis
    values = [t.value for t in ticks]
    if min(values) < 0:
        return AxisResult("unknown", "The axis has negative values.", values, min(values))
    step_px = float(np.median(np.abs(np.diff([t.y for t in ticks]))))
    value_step = abs(slope) * step_px
    baseline = find_bar_baseline(image, min(t.left for t in ticks), max(t.right for t in ticks),
                                 ticks[0].y, ticks[-1].y, step_px)
    if baseline is None:
        return AxisResult("unknown", "No bars standing on a common baseline were found.", values, values[-1])
    base_value = slope * baseline + intercept    # the axis value where the bars start
    if abs(base_value) <= 0.5 * value_step:
        return AxisResult("from_zero", "The bars start at 0 on the value axis.", values, 0.0)
    if base_value < 0:
        return AxisResult("unknown", "The bars start below 0.", values, base_value)
    shown = ticks[-1].text if abs(ticks[-1].value - base_value) <= 0.5 * value_step else _readable(base_value)
    return AxisResult(
        "truncated",
        f"The value axis appears to start at {shown}, not at 0, so differences between bars may look larger than they are.",
        values, float(base_value),
    )


def _readable(value: float) -> str:
    """8318000 -> 8,318,000; 2.764 -> 2.76."""
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3g}"


def _turn(image: Image.Image, tokens: list[Token]) -> tuple[Image.Image, list[Token]]:
    """Horizontal bars as vertical ones: turn the page a quarter to the left,
    so values growing rightward grow upward and bars start at the bottom."""
    width = image.width
    turned = image.rotate(90, expand=True)
    moved = [Token(t.text, t.value, t.top, t.bottom, width - t.right, width - t.left) for t in tokens]
    return turned, moved


def check_axis(image: Image.Image, tokens: list[Token] | None = None) -> AxisResult:
    """Does this bar chart's value axis start at zero? Vertical bars first,
    then horizontal ones."""
    if tokens is None:
        tokens = ocr_tokens(image)
    vertical = _check_frame(image, tokens)
    if vertical.status != "unknown":
        return vertical
    horizontal = _check_frame(*_turn(image, tokens))
    return horizontal if horizontal.status != "unknown" else vertical

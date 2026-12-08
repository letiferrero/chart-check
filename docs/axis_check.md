# Rule-based axis check

The three models do not react to a truncated value axis: in 18 controlled
pairs (the same bar chart with the axis from zero and truncated) their scores
barely move (audit_20261207). This check adds a separate, rule-based answer
for bar charts. It uses no training.

## How it works (`src/chart_check/axis_check.py`)

1. Tesseract (OCR) reads the numbers in the image.
2. Numbers whose right edges line up, evenly spaced, with values growing
   upward in a straight line, are the value axis. Misread numbers off the line
   are dropped; years, log scales, values that are not multiples of the step
   (a "0" read as "8") and negative values give "unknown".
3. The bars are blocks of one colour, taller than a third of a tick step,
   that stop on the same row; the lowest such row is the line they stand on.
   No bars (a line chart, a pie) gives "unknown".
4. The axis value at that line decides: about 0 is `from_zero`, above 0 is
   `truncated`. Horizontal bars are read the same way after a quarter turn.

The API adds `axis_check: {status, reason, lowest_tick}` to `/predict`
when Tesseract is installed (it is in the backend image); `AXIS_CHECK=0`
turns it off. The page shows a box only for `truncated`. The check never
changes the model's scores or decision.

## Measured results

Rules set on the real validation bar charts only, then measured once on test.

| Set | Truncated found | Flags on charts not labelled truncated |
|---|---|---|
| Controlled pairs | 18 of 18 | 0 of 18 |
| Validation (146 bar charts) | 6 of 25 | 3 of 121 (one, 287, is truly truncated but not labelled) |
| Test (175 bar charts) | 10 of 31 | 6 of 144 |
| 26 web charts | 2 of 5 | 0 of 21 |

On test a flag is right 10 times out of 16. It answers "unknown" for most
real charts: no numbers on the axis, small, rotated or blurry labels.

Known errors (test): 3D bars, value labels printed above the bars and lined
up in a column (read as an axis), very small stacked bars. About 1 s per
image on Cloud Run.

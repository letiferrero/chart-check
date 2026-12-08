# Rule-based axis check

The three models do not react to a truncated value axis: on 18 drawn pairs
(the same bar chart with the axis from zero and truncated) their scores barely
move (notebooks/Chart_Check_complete.ipynb, section 15.3). This check adds a
separate, rule-based answer for bar charts. It uses no training.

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

It runs on request. Under every result the page suggests "Read the axis"
(for bar charts with numbers on the axis); the button calls `POST /check-axis`, which answers
`{status, reason, lowest_tick}`, and the page shows the answer for every
status (truncated, from zero, could not be read). `/predict?axis_check=true`
adds the same `axis_check` field to an analysis. Tesseract is installed in the
backend image; `AXIS_CHECK=0` turns the check off (then `/check-axis` answers
404). The check never changes the model's scores or decision.

## Measured results

Rules set on the real validation bar charts only, then measured once on test.

| Set | Truncated found | Flags on charts not labelled truncated |
|---|---|---|
| Drawn pairs (`experiments/chart_check_experiments/drawn.py`) | 18 of 18 | 0 of 18 |
| Validation (146 bar charts) | 6 of 25 | 3 of 121 (one, 287, is truly truncated but not labelled) |
| Test (175 bar charts) | 10 of 31 | 6 of 144 |

On test a flag is right 10 times out of 16. It answers "unknown" for most
real charts: no numbers on the axis, small, rotated or blurry labels.

### Before and after, with each website model

"After" = the model's warning or the check's flag, on all 500 real test charts
(the check run on every chart, not only bar charts). Descriptive: nothing was
tuned on these numbers.

| Deployed model | "Truncated axis" warning on the 43 truncated test charts | Same warning on other charts | Verdict accuracy (500 charts) |
|---|---|---|---|
| CNN B | 0 → 12 | 0 → 14 | 79.4 % → 79.4 % |
| EfficientNet C | 8 → 16 | 12 → 24 | 81.8 % → 81.8 % |
| SigLIP C | 15 → 20 | 6 → 18 | 88.6 % → 88.4 % |

The check gives the right reason for more truncated charts, above all to the
weaker models, but its flags are wrong about as often as right, and the
misleading / clean verdict barely moves: the models already call most
truncated charts misleading, often for another reason. It explains; it is not
a better detector.

Known errors (test): 3D bars, value labels printed above the bars and lined
up in a column (read as an axis), very small stacked bars. About 1 s per
image on Cloud Run.

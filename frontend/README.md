# Chart Check website

Plain HTML, CSS and JavaScript. No build step and nothing to install.
It follows the Prediction API contract, version 0.1.

## Run it

From the repository root:

```
python3 frontend/server.py
```

Then open http://127.0.0.1:8000. In demo mode you can also open
`public/index.html` directly with a double click.

## Files

| File | What it is for |
|---|---|
| `public/index.html` | Main page: upload (file, drop or paste), real example charts, results, model comparison |
| `public/how-it-works.html` | The four steps, how to read a result (with a score slider), the 12 issues as flip cards, the models, limits |
| `public/spot.html` | "Spot the issue": a quiz on real Misviz charts |
| `public/css/styles.css` | All the styling. Light and dark colours are at the top |
| `public/js/config.js` | Settings: demo mode, size limit, API address, model names |
| `public/js/theme.js` | Light / dark mode (system setting or the header toggle) |
| `public/js/categories.js` | Names, definitions, what to check, and drawings (with and without the issue) of the 12 categories |
| `public/js/evidence.js` | **Generated** by `scripts/site_evidence.py`: what each score band meant on the 500 test charts |
| `public/js/scores.js` | Scores in words (verdict, strength) and the matching evidence |
| `public/js/ui.js` | Shared pieces: gauge, bars |
| `public/js/mock.js` | Invented responses for demo mode |
| `public/js/api.js` | Calls the API, checks its response, explains errors |
| `public/js/app.js` | Behaviour of the main page |
| `public/js/share.js` | "Save result as image", drawn in the browser |
| `public/js/how-it-works.js`, `public/js/spot.js` | Behaviour of the other two pages |
| `server.py` | Serves the site and adds the secret key to API calls |
| `.env.example` | Template for the private settings |

## Real example and quiz charts (`/media/`)

The example charts and the quiz are real Misviz charts, published on the web by
third parties, so they are **not in Git** and not in a public bucket.
`scripts/site_media.py` builds them (images, `examples.json`, `quiz.json`, each
with its source link) from the real data; they are copied to the private bucket
`gs://chart-check-site-media`, and the API serves them at `GET /media/...`
(`src/chart_check/api/media.py`). The site passes `/media/` on to the API
(`CHART_MEDIA_URL`). Without them, the example strip is hidden and the quiz says
it could not load.

```bash
PYTHONPATH=src python scripts/site_media.py /tmp/site-media --data <real dataset folder>
gcloud storage rsync /tmp/site-media gs://chart-check-site-media --recursive
```

The numbers in `evidence.js` come from the recorded predictions: after a model changes on
the site, run `PYTHONPATH=src python scripts/site_evidence.py` from the repository root.

## Connect the API

```
Browser -> server.py (adds the key) -> FastAPI (checks key and image) -> model
```

1. Run FastAPI on another port, such as 8001, because the website uses 8000.
2. Copy `.env.example` to `.env` and fill in the address and key. Never commit `.env`
   and never put the key inside `public/`.
3. Make FastAPI check the same key. The contract does not define this yet: agree on the
   header name and on the status for a wrong key (the website understands 401 and 403).
4. Set `USE_MOCK` to `false` in `public/js/config.js` and restart the server.

FastAPI must validate the image itself. The checks in the browser only help the visitor.

For errors, `detail` can be a text or the list FastAPI sends for 422. The page shows
either one for 400, 413, 415 and 422. To stop showing it, edit `readDetails` in `api.js`.

## Deploy (with Person 2)

The site needs `server.py` running, with the values of `.env` set as environment
variables on the host, plus `HOST=0.0.0.0` and the host's `PORT`. Use HTTPS, and add
rate limiting before making it public: `/api/predict` has no login, so anyone who can
open the site can use the model through it.

## Image clarity check

Each upload is checked in order: first that the image is clear (pixel size and
blur, in the browser), then that it is a chart (`/check-chart`), and only then can
it be analyzed. An image that fails either check offers only "Check another chart".
A too small image is told the minimum size (480 × 160 pixels, longer × shorter side).

See `../docs/image_quality_warning.md` for the provisional heuristics and their
limitations. They are not a validated readability classifier.

Run the flow checks from the repository root:

```bash
node --test frontend/tests/quality.test.cjs
```

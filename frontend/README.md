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
| `public/index.html` | Main page: upload, preview, results, errors |
| `public/how-it-works.html` | Explanations, categories and limits |
| `public/css/styles.css` | All the styling. Colours are at the top |
| `public/js/config.js` | Settings: demo mode, size limit, API address |
| `public/js/categories.js` | Names, texts and drawings of the 12 categories |
| `public/js/mock.js` | Invented responses for demo mode |
| `public/js/api.js` | Calls the API, checks its response, explains errors |
| `public/js/app.js` | Behaviour of the main page |
| `public/js/how-it-works.js` | Fills the category list on the How it works page |
| `server.py` | Serves the site and adds the secret key to API calls |
| `.env.example` | Template for the private settings |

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

"""Serves the website and passes charts to the model API.

The browser calls /api/predict on this server, and this server adds the secret key.
The key therefore never reaches the browser. Only Python's standard library is used.

Run with:  python3 frontend/server.py
"""

import os
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlencode, urlsplit

HERE = Path(__file__).resolve().parent
# Slightly above MAX_FILE_BYTES in config.js, because the form adds a little.
MAX_REQUEST_BYTES = 11 * 1024 * 1024
MAX_ERROR_BYTES = 64 * 1024
TIMEOUT_SECONDS = 60


def load_env(path: Path) -> None:
    """Read KEY=value lines. Variables already set on the machine win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            os.environ.setdefault(name.strip(), value.strip())


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow redirects, so the key is not sent to another address."""

    def redirect_request(self, *args, **kwargs):
        return None


opener = urllib.request.build_opener(NoRedirect)


class Handler(SimpleHTTPRequestHandler):
    timeout = 90  # seconds before dropping a stalled browser connection

    def __init__(self, *args, **kwargs):
        # Only "public" is served: .env and this file stay private.
        super().__init__(*args, directory=str(HERE / "public"), **kwargs)

    def translate_path(self, path):
        # Refuse tricks such as "..\" that could reach .env on Windows.
        wanted = super().translate_path(path)
        if "\\" in unquote(path):
            return str(HERE / "public" / "not-found")
        return wanted

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-cache")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob: data:; frame-ancestors 'none'",
        )
        super().end_headers()

    def do_GET(self):
        path = urlsplit(self.path).path
        if path.startswith("/media/"):
            media_url = os.environ.get("CHART_MEDIA_URL", "")
            api_url = os.environ.get("CHART_API_URL", "")
            if not media_url and api_url.endswith("/predict"):
                media_url = api_url[: -len("/predict")] + "/media"
            if not media_url or ".." in path:
                return self.reply(404)
            return self.forward(media_url + path[len("/media"):], None, "GET")
        if path != "/api/models":
            return super().do_GET()

        models_url = os.environ.get("CHART_MODELS_URL", "")
        api_url = os.environ.get("CHART_API_URL", "")
        if not models_url and api_url.endswith("/predict"):
            models_url = api_url[: -len("predict")] + "models"
        if not models_url:
            return self.reply(501)  # API not connected yet
        self.forward(models_url, None, "GET")

    def do_POST(self):
        parts = urlsplit(self.path)
        if parts.path not in ("/api/predict", "/api/check-chart"):
            return self.reply(404)

        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self.reply(411)
        if length <= 0:
            return self.reply(400)
        if length > MAX_REQUEST_BYTES:
            return self.reply(413)
        body = self.rfile.read(length)

        api_url = os.environ.get("CHART_API_URL", "")
        if parts.path == "/api/check-chart":
            check_url = os.environ.get("CHART_CHECK_URL", "")
            if not check_url and api_url.endswith("/predict"):
                check_url = api_url[: -len("predict")] + "check-chart"
            if not check_url:
                return self.reply(501)  # API not connected yet
            return self.forward(check_url, body, "POST")

        if not api_url:
            return self.reply(501)  # API not connected yet

        # Only the chosen model is passed on, nothing else from the address.
        model = parse_qs(parts.query).get("model", [""])[0]
        if model:
            api_url += "?" + urlencode({"model": model})
        self.forward(api_url, body, "POST")

    def forward(self, url, body, method):
        """Send the request to the model API, with the key, and reply with its answer."""
        headers = {}
        if body is not None:
            headers["Content-Type"] = self.headers.get("Content-Type", "")
        key = os.environ.get("CHART_API_KEY", "")
        if key:
            header = os.environ.get("CHART_API_KEY_HEADER") or "X-API-Key"
            prefix = os.environ.get("CHART_API_KEY_PREFIX", "")
            headers[header] = f"{prefix} {key}".strip()

        # The upload is passed on exactly as received.
        content_type = "application/json"
        try:
            request = urllib.request.Request(url, data=body, headers=headers, method=method)
            with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
                status, answer = response.status, response.read()
                content_type = response.headers.get("Content-Type", content_type)
        except urllib.error.HTTPError as error:
            # Redirects are refused, so report them as a bad answer.
            status, answer = (error.code if error.code >= 400 else 502), b"{}"
            # Pass on the explanation ("detail") only for problems with the upload,
            # so internal errors are not shown to visitors.
            if status in (400, 404, 413, 415, 422):
                try:
                    answer = error.read(MAX_ERROR_BYTES)
                except OSError:
                    pass
        except TimeoutError:
            status, answer = 504, b"{}"
        except (OSError, ValueError) as error:
            timed_out = isinstance(getattr(error, "reason", None), TimeoutError)
            self.log_error("Model API unreachable: %s", error)
            status, answer = (504 if timed_out else 502), b"{}"
        self.reply(status, answer, content_type if status == 200 else "application/json")

    def reply(self, status, body=b"{}", content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    load_env(HERE / ".env")
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"Chart Check is running at http://{host}:{port}", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()

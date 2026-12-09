"""The /media/ route that serves the website's real example and quiz charts."""
from fastapi.testclient import TestClient

from chart_check.api import main, media


def client(monkeypatch, files):
    calls = []

    def download(path):
        calls.append(path)
        return files.get(path)

    monkeypatch.setattr(media, "_download", download)
    monkeypatch.setattr(media, "_cache", {})
    return TestClient(main.app), calls


def test_serves_manifests_and_charts_with_their_type(monkeypatch):
    test, _ = client(monkeypatch, {"examples.json": b"[]", "charts/real-test-532.png": b"\x89PNG"})
    answer = test.get("/media/examples.json")
    assert answer.status_code == 200 and answer.headers["content-type"] == "application/json"
    answer = test.get("/media/charts/real-test-532.png")
    assert answer.status_code == 200 and answer.headers["content-type"] == "image/png"
    assert answer.content == b"\x89PNG"


def test_only_the_files_of_the_site_can_be_read(monkeypatch):
    test, calls = client(monkeypatch, {"secret.txt": b"no"})
    for path in ["secret.txt", "../model.keras", "charts/x.png", "charts/real-test-1.jpg"]:
        assert test.get(f"/media/{path}").status_code == 404
    assert calls == []   # the bucket is not even asked


def test_missing_file_is_404_and_files_are_cached(monkeypatch):
    test, calls = client(monkeypatch, {"quiz.json": b"[]"})
    assert test.get("/media/charts/real-test-9.png").status_code == 404
    test.get("/media/quiz.json")
    test.get("/media/quiz.json")
    assert calls.count("quiz.json") == 1


def test_unreadable_bucket_is_503(monkeypatch):
    def broken(path):
        raise media.ModelStoreError("no access")

    monkeypatch.setattr(media, "_download", broken)
    monkeypatch.setattr(media, "_cache", {})
    assert TestClient(main.app).get("/media/quiz.json").status_code == 503

"""Rule-based axis check: number parsing, axis reading and bar baseline,
without Tesseract (tokens are given), plus the API field."""
import pytest
from PIL import Image, ImageDraw

from chart_check import axis_check as A


@pytest.mark.parametrize("text,value", [
    ("2,000", 2000.0), ("1.000", 1000.0), ("7.5", 7.5), ("75%", 75.0), ("$500", 500.0),
    ("2k", 2000.0), ("1.5M", 1.5e6), ("-20", -20.0), ("0", 0.0), ("2,5", 2.5),
])
def test_parse_number(text, value):
    assert A.parse_number(text) == value


@pytest.mark.parametrize("text", ["2011a", "abc", "", "12:30", "1-2"])
def test_parse_number_refuses_words(text):
    assert A.parse_number(text) is None


def tokens(values_and_ys, right=60):
    return [A.Token(str(v), float(v), right - 30, right, y - 8, y + 8) for v, y in values_and_ys]


def bar_chart(baseline=400, tops=(150, 250, 320), width=600, height=500, background="white"):
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    for i, top in enumerate(tops):
        x = 120 + i * 150
        draw.rectangle([x, top, x + 90, baseline], fill=(68, 114, 196))
    draw.line([(80, baseline + 1), (width - 20, baseline + 1)], fill=(40, 40, 40), width=2)
    return image


def test_axis_tolerates_a_misread_and_a_missing_tick():
    # 4.15 read as 415, and 4.1 not read at all
    column = tokens([(4.35, 100), (4.3, 140), (4.25, 180), (4.2, 220), (415, 260), (4.05, 340), (4.0, 380)])
    ticks, slope, intercept = A._as_axis(column)
    assert [t.value for t in ticks] == [4.35, 4.3, 4.25, 4.2, 4.05, 4.0]
    assert slope < 0


def test_axis_refuses_values_off_their_step():
    # "80, 70, 60" read as "88, 78, 68": not multiples of the step
    assert A._as_axis(tokens([(88, 100), (78, 150), (68, 200), (58, 250)])) is None


def test_axis_refuses_years_and_log_scales():
    assert A._as_axis(tokens([(2013, 100), (2012, 150), (2011, 200), (2010, 250)])) is None
    assert A._as_axis(tokens([(1000, 100), (100, 150), (10, 200), (1, 250)])) is None


def test_truncated_bar_chart_is_flagged():
    # ticks 80..50 every 50 px; the bars stand on the 50 tick (y = 400)
    image = bar_chart(baseline=400)
    result = A.check_axis(image, tokens([(80, 250), (70, 300), (60, 350), (50, 400)]))
    assert result.status == "truncated"
    assert result.lowest_tick == pytest.approx(50, abs=1)
    assert "50" in result.reason


def test_bars_from_zero_are_not_flagged_even_without_a_zero_label():
    # ticks 30..10 every 50 px, 0 unread: the bars stand where 0 would be (y = 400)
    image = bar_chart(baseline=400)
    result = A.check_axis(image, tokens([(30, 250), (20, 300), (10, 350)]))
    assert result.status == "from_zero"


def test_a_line_chart_gives_unknown():
    image = Image.new("RGB", (600, 500), "white")
    ImageDraw.Draw(image).line([(100, 380), (300, 260), (500, 300)], fill=(200, 40, 40), width=3)
    result = A.check_axis(image, tokens([(80, 250), (70, 300), (60, 350), (50, 400)]))
    assert result.status == "unknown"


def test_no_axis_gives_unknown():
    assert A.check_axis(bar_chart(), []).status == "unknown"


def test_horizontal_bars_with_a_truncated_bottom_axis():
    # value axis along the bottom: 50 at x=150 ... 80 at x=450; bars start at x=150
    image = Image.new("RGB", (600, 500), "white")
    draw = ImageDraw.Draw(image)
    for i, end in enumerate([440, 330, 260]):
        y = 80 + i * 110
        draw.rectangle([150, y, end, y + 70], fill=(68, 114, 196))
    axis = [A.Token(str(v), float(v), x - 12, x + 12, 420, 436) for v, x in [(50, 150), (60, 250), (70, 350), (80, 450)]]
    result = A.check_axis(image, axis)
    assert result.status == "truncated"


@pytest.mark.skipif(not A.available(), reason="Tesseract is not installed")
def test_end_to_end_with_tesseract():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from io import BytesIO

    def draw(start):
        fig, ax = plt.subplots(figsize=(8, 5), dpi=110)
        ax.bar(["A", "B", "C"], [81, 84, 88])
        ax.set_ylim(start, 92 if start else 100)
        buffer = BytesIO()
        fig.savefig(buffer, format="png")
        plt.close(fig)
        return Image.open(buffer)

    assert A.check_axis(draw(78)).status == "truncated"
    assert A.check_axis(draw(0)).status == "from_zero"


def api_client(monkeypatch, available=True):
    from fastapi.testclient import TestClient
    from chart_check.api import main

    class FakeModel:
        version = "fake"

        def scores(self, image):
            return [0.1] * 12

    monkeypatch.setattr(main, "get_model", lambda: FakeModel())
    monkeypatch.setattr(A, "available", lambda: available)
    monkeypatch.setattr(A, "check_axis", lambda image: A.AxisResult("truncated", "starts at 50", [80, 50], 50.0))
    return TestClient(main.app)


def png():
    from io import BytesIO
    buffer = BytesIO()
    Image.new("RGB", (64, 64), "white").save(buffer, format="PNG")
    return {"file": ("c.png", buffer.getvalue(), "image/png")}


def test_predict_runs_the_axis_check_only_when_asked(monkeypatch):
    client = api_client(monkeypatch)
    assert "axis_check" not in client.post("/predict", files=png()).json()
    answer = client.post("/predict?axis_check=true", files=png()).json()
    assert answer["axis_check"] == {"status": "truncated", "reason": "starts at 50", "lowest_tick": 50.0}


def test_check_axis_endpoint(monkeypatch):
    client = api_client(monkeypatch)
    response = client.post("/check-axis", files=png())
    assert response.status_code == 200
    assert response.json() == {"status": "truncated", "reason": "starts at 50", "lowest_tick": 50.0}


def test_check_axis_endpoint_without_tesseract(monkeypatch):
    client = api_client(monkeypatch, available=False)
    assert client.post("/check-axis", files=png()).status_code == 404
    assert "axis_check" not in client.post("/predict?axis_check=true", files=png()).json()


def test_check_axis_can_be_turned_off(monkeypatch):
    client = api_client(monkeypatch)
    monkeypatch.setenv("AXIS_CHECK", "0")
    assert client.post("/check-axis", files=png()).status_code == 404


def test_readable_numbers():
    assert A._readable(8318000.4) == "8,318,000"
    assert A._readable(2.7642) == "2.76"

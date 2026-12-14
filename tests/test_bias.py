import json
from datetime import date

import pandas as pd

from config import load
from core.levels import Levels
from bias.charts import bias_chart_frames, render_bias_charts
from bias.gemini_bias import parse_bias, cached_bias
from tests.helpers import bars

S = load()


def test_parse_valid_json():
    txt = '```json\n{"bias": "Bullish", "confidence": 8, "reason": "HH/HL on 4H"}\n```'
    assert parse_bias(txt) == ("Bullish", 8, "HH/HL on 4H")


def test_parse_garbage_is_consolidation():
    assert parse_bias("I think gold goes up")[0:2] == ("Consolidation", 0)


def test_low_confidence_is_consolidation():
    b, c, _ = parse_bias('{"bias": "Bearish", "confidence": 5, "reason": "x"}')
    assert (b, c) == ("Consolidation", 5)


def test_unknown_label_is_consolidation():
    assert parse_bias('{"bias": "Up", "confidence": 9, "reason": "x"}')[0] == "Consolidation"


def _frames():
    d1 = bars([(2400, 2410, 2390, 2405)] * 70, "2026-05-01", "D")
    h4 = bars([(2400, 2410, 2390, 2405)] * 200, "2026-06-20", "4h")
    return d1, h4


def test_charts_exclude_trading_day_bars():
    d1, h4 = _frames()
    day = pd.Timestamp("2026-07-01")
    d, h = bias_chart_frames(d1, h4, day)
    assert d.index[-1] < day and h.index[-1] + pd.Timedelta("4h") <= day
    assert len(d) <= 60 and len(h) <= 90


def test_render_writes_two_pngs(tmp_path):
    d1, h4 = _frames()
    lv = Levels(2410, 2390, date(2026, 6, 30))
    p1, p2 = render_bias_charts(d1, h4, pd.Timestamp("2026-07-01"), lv, tmp_path)
    assert p1.exists() and p2.exists()


def test_cached_bias_reads_file_or_consolidation(tmp_path):
    s = load(DATA_DIR=tmp_path)
    (tmp_path / "bias").mkdir()
    (tmp_path / "bias" / "2026-07-01.json").write_text(json.dumps({"bias": "Bearish", "confidence": 7}))
    assert cached_bias(date(2026, 7, 1), s) == "Bearish"
    assert cached_bias(date(2026, 7, 2), s) == "Consolidation"


# ---------- resilience ----------
class _Resp:
    def __init__(self, code, payload):
        self.status_code, self._p = code, payload

    def json(self):
        return self._p

    def raise_for_status(self):
        import requests
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


def _ok(text):
    return _Resp(200, {"candidates": [{"content": {"parts": [{"text": text}]}}]})


def test_falls_back_and_retries_server_errors(monkeypatch, tmp_path):
    import requests
    import bias.gemini_bias as gb
    calls = []
    script = iter([requests.Timeout(), requests.Timeout(),                       # model 1 times out
                   _Resp(503, {"error": {"message": "overloaded"}}),            # model 2: 503 then OK
                   _ok('{"bias": "Bullish", "confidence": 7, "reason": "ok ok ok"}')])

    def fake_post(url, **kw):
        calls.append(url.split("/models/")[1].split(":")[0])
        nxt = next(script)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt
    monkeypatch.setattr(gb.requests, "post", fake_post)
    monkeypatch.setattr(gb.time, "sleep", lambda s: None)
    img = tmp_path / "x.png"
    img.write_bytes(b"png")
    text, model = gb.ask_gemini([img], load(GEMINI_API_KEY="k"))
    assert "Bullish" in text and model == gb.MODELS[1]
    assert calls == [gb.MODELS[0], gb.MODELS[0], gb.MODELS[1], gb.MODELS[1]]


def test_error_message_includes_status(monkeypatch, tmp_path):
    import pytest
    import bias.gemini_bias as gb
    monkeypatch.setattr(gb.requests, "post", lambda url, **kw: _Resp(403, {"error": {"message": "key revoked"}}))
    monkeypatch.setattr(gb.time, "sleep", lambda s: None)
    img = tmp_path / "x.png"
    img.write_bytes(b"png")
    with pytest.raises(RuntimeError, match="403.*key revoked"):
        gb.ask_gemini([img], load(GEMINI_API_KEY="k"))

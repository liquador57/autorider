import json
from datetime import datetime

from config import load
from dashboard.keycheck import key_status, KeyChecker

NOW = datetime(2026, 11, 18, 12, 0)


def _bias(tmp_path, day="2026-11-18"):
    d = tmp_path / "bias"
    d.mkdir(exist_ok=True)
    p = d / f"{day}.json"
    p.write_text(json.dumps({"bias": "Bearish", "confidence": 8, "model": "gemini-3.1-flash-lite"}))
    return p


def test_not_set(tmp_path):
    st = key_status(load(DATA_DIR=tmp_path, GEMINI_API_KEY=""), KeyChecker(lambda k: (True, 200)), NOW)
    assert st["state"] == "not_set"


def test_invalid(tmp_path):
    st = key_status(load(DATA_DIR=tmp_path, GEMINI_API_KEY="bad"), KeyChecker(lambda k: (False, 400)), NOW)
    assert st["state"] == "invalid" and "400" in st["detail"]


def test_active_when_used_today(tmp_path):
    _bias(tmp_path)
    st = key_status(load(DATA_DIR=tmp_path, GEMINI_API_KEY="k"), KeyChecker(lambda k: (True, 200)), NOW)
    assert st["state"] == "active" and st["model"] == "gemini-3.1-flash-lite"
    assert st["bias_today"] == "Bearish"


def test_idle_when_not_used_today(tmp_path):
    _bias(tmp_path, "2026-11-17")
    st = key_status(load(DATA_DIR=tmp_path, GEMINI_API_KEY="k"), KeyChecker(lambda k: (True, 200)), NOW)
    assert st["state"] == "idle" and st["last_used"].startswith("2026-")


def test_checker_caches_per_key():
    calls = []
    chk = KeyChecker(lambda k: calls.append(k) or (True, 200), ttl_s=600)
    chk("a"); chk("a"); chk("b")
    assert calls == ["a", "b"]


def test_network_error_is_unknown_not_invalid(tmp_path):
    st = key_status(load(DATA_DIR=tmp_path, GEMINI_API_KEY="k"), KeyChecker(lambda k: (None, 0)), NOW)
    assert st["state"] == "unknown"

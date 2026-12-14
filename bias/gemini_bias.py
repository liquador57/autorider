"""Daily bias from Gemini vision, cached per day in data/bias/YYYY-MM-DD.json.

The key is read from .env (GEMINI_API_KEY) and is never logged.
"""
import base64
import json
import re
import time
from datetime import date
from pathlib import Path

import requests

LABELS = {"Bullish", "Bearish", "Consolidation"}
# Tried in order. 3.1-flash-lite first: on 2026-11-18 gemini-3.5-flash took ~40 s or
# timed out even on tiny prompts. Keep one model per backfill so days are comparable.
MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash"]
URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

PROMPT = """You are reading XAUUSD (gold) charts for a trader who uses liquidity sweeps of the
previous day's high/low. Image 1 is the Daily chart, image 2 is the 4-hour chart, both ending at the
close BEFORE today's session. Red dashed line = previous day high, green = previous day low.

Judge today's directional bias from higher-timeframe market structure (higher highs/lows vs lower
highs/lows, where price sits in the recent range, momentum). If structure is mixed or price is
mid-range, answer Consolidation.

Reply with ONLY this JSON, no other text:
{"bias": "Bullish" | "Bearish" | "Consolidation", "confidence": 1-10, "reason": "<one short paragraph>"}"""


def parse_bias(text: str, min_conf: int = 6) -> tuple[str, int, str]:
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        obj = json.loads(m.group(0)) if m else None
        bias, conf, reason = obj["bias"], int(obj["confidence"]), str(obj.get("reason", ""))
    except (ValueError, TypeError, KeyError, AttributeError):
        return "Consolidation", 0, "parse_error"
    if bias not in LABELS:
        return "Consolidation", conf, f"unknown label {bias!r}"
    if conf < min_conf:
        return "Consolidation", conf, reason
    return bias, conf, reason


def _path(day: date, s) -> Path:
    return Path(s.DATA_DIR) / "bias" / f"{day:%Y-%m-%d}.json"


def cached_bias(day: date, s) -> str:
    p = _path(day, s)
    if not p.exists():
        return "Consolidation"
    return json.loads(p.read_text()).get("bias", "Consolidation")


def _err_text(r) -> str:
    try:
        return r.json().get("error", {}).get("message", "")[:200]
    except ValueError:
        return ""


def ask_gemini(images: list[Path], s, timeout=45, attempts=2) -> tuple[str, str]:
    """Returns (reply text, model used). Tries each model in MODELS; retries
    rate limits (429) and server errors (5xx) after a pause; moves on after
    timeouts or other errors. Raises RuntimeError with the last status/message."""
    if not s.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY missing in .env")
    parts = [{"text": PROMPT}] + [
        {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(p.read_bytes()).decode()}}
        for p in images
    ]
    body = {"contents": [{"parts": parts}], "generationConfig": {"temperature": 0.2}}
    last_err = "no attempt made"
    for model in MODELS:
        for attempt in range(attempts):
            try:
                r = requests.post(URL.format(model=model), json=body, timeout=timeout,
                                  headers={"x-goog-api-key": s.GEMINI_API_KEY})
            except requests.RequestException as e:
                last_err = f"{model}: {type(e).__name__}"
                continue
            if r.status_code == 429 or r.status_code >= 500:
                last_err = f"{model}: HTTP {r.status_code} {_err_text(r)}"
                time.sleep(20 * (attempt + 1))
                continue
            if r.status_code >= 400:
                last_err = f"{model}: HTTP {r.status_code} {_err_text(r)}"
                break                       # bad key / unknown model: next model
            try:
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            except (ValueError, KeyError, IndexError):
                last_err = f"{model}: unexpected reply"
                continue
            if len(text) >= 20:
                return text, model
            last_err = f"{model}: reply too short"
    raise RuntimeError(f"Gemini unavailable ({last_err})")


def get_bias(day: date, s, d1, h4, levels) -> str:
    """Cached bias for `day`, asking Gemini (and caching) if missing."""
    p = _path(day, s)
    if p.exists():
        return cached_bias(day, s)
    from bias.charts import render_bias_charts
    imgs = render_bias_charts(d1, h4, day, levels, Path(s.DATA_DIR) / "bias" / "charts")
    text, model = ask_gemini(list(imgs), s)
    bias, conf, reason = parse_bias(text, s.BIAS_MIN_CONFIDENCE)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"bias": bias, "confidence": conf, "reason": reason, "model": model}, indent=1))
    return bias

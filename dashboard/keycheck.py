"""Gemini key status for the dashboard: not_set / invalid / unknown / active / idle.

Validity is checked by listing models (free, uses no AI quota) and cached per key.
'Active' = the key works and today's bias was read; 'idle' = works, not used today.
The key itself is never returned or logged.
"""
import json
import time
from datetime import datetime
from pathlib import Path

import requests

MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"


def google_check(key: str) -> tuple[bool | None, int]:
    """(True, 200) valid / (False, code) rejected / (None, 0) couldn't reach Google."""
    try:
        r = requests.get(MODELS_URL, headers={"x-goog-api-key": key}, params={"pageSize": 1}, timeout=10)
    except requests.RequestException:
        return None, 0
    return (True, 200) if r.ok else (False, r.status_code)


class KeyChecker:
    def __init__(self, check=google_check, ttl_s: float = 600):
        self.check, self.ttl, self.cache = check, ttl_s, {}

    def __call__(self, key: str):
        hit = self.cache.get(key)
        if hit and time.monotonic() - hit[0] < self.ttl:
            return hit[1]
        res = self.check(key)
        if res[0] is not None:            # don't cache network failures
            self.cache = {key: (time.monotonic(), res)}
        return res


def key_status(s, checker: KeyChecker, now: datetime | None = None) -> dict:
    now = now or datetime.now()
    out = {"state": "not_set", "detail": "", "last_used": None, "model": None, "bias_today": None}
    bias_dir = Path(s.DATA_DIR) / "bias"
    files = sorted(bias_dir.glob("*.json"), key=lambda p: p.stat().st_mtime) if bias_dir.exists() else []
    if files:
        out["last_used"] = datetime.fromtimestamp(files[-1].stat().st_mtime).isoformat(timespec="minutes")
        out["model"] = json.loads(files[-1].read_text()).get("model")
    today = bias_dir / f"{now:%Y-%m-%d}.json"
    if today.exists():
        out["bias_today"] = json.loads(today.read_text()).get("bias")

    if not s.GEMINI_API_KEY:
        out["detail"] = "No GEMINI_API_KEY in .env"
        return out
    ok, code = checker(s.GEMINI_API_KEY)
    if ok is None:
        out.update(state="unknown", detail="Couldn't reach Google to check the key")
    elif not ok:
        out.update(state="invalid", detail=f"Google rejected the key (HTTP {code})")
    elif today.exists():
        out.update(state="active", detail="Key works; used today for the daily bias")
    else:
        out.update(state="idle", detail="Key works; not used yet today")
    return out

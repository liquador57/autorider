"""Append-only trade journal: data/journal.jsonl (one JSON event per line)."""
import json
from datetime import datetime
from pathlib import Path


def _path(s) -> Path:
    return Path(s.DATA_DIR) / "journal.jsonl"


_listeners: list = []      # e.g. Telegram alerts; called after each line is written


def subscribe(fn) -> None:
    _listeners.append(fn)


def unsubscribe(fn) -> None:
    if fn in _listeners:
        _listeners.remove(fn)


def append(s, event: dict) -> None:
    p = _path(s)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": datetime.now().isoformat(timespec="seconds"), **event}
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    for fn in list(_listeners):
        try:
            fn(s, rec)
        except Exception:  # noqa: BLE001 - an alert problem must never stop the bot
            pass


def read_all(s) -> list[dict]:
    p = _path(s)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def read_today(s) -> list[dict]:
    today = datetime.now().date().isoformat()
    return [e for e in read_all(s) if str(e.get("ts", "")).startswith(today)]

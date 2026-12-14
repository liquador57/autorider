"""High-impact (red) news: fetch this week's calendar, tag trades near events.
News never blocks trading; it is context only."""
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

FEED = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"


@dataclass(frozen=True)
class NewsEvent:
    time_utc: pd.Timestamp     # naive UTC
    currency: str
    title: str


def parse_events(raw: list[dict]) -> list[NewsEvent]:
    out = []
    for e in raw:
        if e.get("impact") != "High":
            continue
        try:
            t = pd.Timestamp(e["date"]).tz_convert("UTC").tz_localize(None)
        except (ValueError, KeyError, TypeError):
            continue
        out.append(NewsEvent(t, e.get("country", ""), e.get("title", "")))
    return sorted(out, key=lambda x: x.time_utc)


def fetch_week(s) -> list[NewsEvent]:
    """Download (or reuse today's cached copy of) this week's calendar."""
    path = Path(s.DATA_DIR) / "news" / f"{pd.Timestamp.utcnow():%G-W%V}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.exists() and (pd.Timestamp.now().timestamp() - path.stat().st_mtime) < 6 * 3600
    if not fresh:
        try:
            r = requests.get(FEED, timeout=20, headers={"User-Agent": "xauusd-bot"})
            r.raise_for_status()
            path.write_text(r.text, encoding="utf-8")
        except requests.RequestException:
            if not path.exists():
                return []
    return parse_events(json.loads(path.read_text(encoding="utf-8")))


def tag_for(t_utc, events: list[NewsEvent], window_min: int = 30) -> str | None:
    t = pd.Timestamp(t_utc)
    w = pd.Timedelta(minutes=window_min)
    for e in events:
        if abs(e.time_utc - t) <= w:
            return f"{e.currency} {e.title}"
    return None

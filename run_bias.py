"""Fill data/bias/ with Gemini daily-bias reads for past trading days (resumable).

  .venv\Scripts\python.exe run_bias.py --from 2026-05-01 --to 2026-11-14
"""
import argparse
import time
from datetime import datetime, timedelta

import pandas as pd

from config import load
from bias.gemini_bias import _path, get_bias
from core.levels import previous_day_levels
from feeds.mt5_data import connect, fetch_d1, fetch_h4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", required=True)
    ap.add_argument("--to", dest="end", required=True)
    ap.add_argument("--pause", type=float, default=7.0, help="seconds between Gemini calls (free tier)")
    a = ap.parse_args()
    s = load()
    connect(s)
    start, end = datetime.fromisoformat(a.start), datetime.fromisoformat(a.end)
    # MT5 ranges exclude the bar opening exactly at `end`, so fetch one day further
    d1 = fetch_d1(s.SYMBOL, start - timedelta(days=120), end + timedelta(days=1))
    h4 = fetch_h4(s.SYMBOL, start - timedelta(days=30), end + timedelta(days=1))
    days = [d for d in d1.index if start <= d <= end]
    todo = [d for d in days if not _path(d.date(), s).exists()]
    print(f"{len(days)} trading days in range, {len(todo)} still need a bias read", flush=True)
    for day in days:
        if _path(day.date(), s).exists():
            continue
        lv = previous_day_levels(d1, day)
        if lv is None:
            continue
        try:
            print(day.date(), get_bias(day.date(), s, d1, h4, lv), flush=True)
        except RuntimeError as e:
            print(day.date(), "FAILED:", e, "- rerun later to resume", flush=True)
            break
        time.sleep(a.pause)


if __name__ == "__main__":
    main()

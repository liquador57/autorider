"""Download Dukascopy XAUUSD 1-minute BID + ASK candles (free history) and build one parquet.

  python scripts/download_dukascopy.py --from 2021-11-01 --to 2026-11-19 --out data/history/dukascopy

Raw daily .bi5 files are cached under <out>/raw (resumable). The built file
<out>/XAUUSD_M1.parquet is in broker server time (NY+7, see core/clock.py),
bid OHLC + `spread` (ask - bid at the bar open, price units), the same layout
as feeds/mt5_data.py. Load it with feeds.history.load_history_m1.
"""
import argparse
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from feeds.history import build_parquet  # noqa: E402

URL = "https://datafeed.dukascopy.com/datafeed/{sym}/{y}/{m:02d}/{d:02d}/{side}_candles_min_1.bi5"


DELAY = 0.5   # s between requests per worker; Dukascopy answers 503 when hit too fast


def _fetch(url: str, dest: Path) -> str:
    if dest.exists():
        return "cached"
    for attempt in range(6):
        time.sleep(DELAY)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=90) as r:
                data = r.read()
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code == 404:          # no file for that day (e.g. holiday) -> mark empty
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"")
                return "404"
            time.sleep(min(60, 5 * 2 ** attempt))
        except Exception:  # noqa: BLE001
            time.sleep(min(60, 2 ** attempt))
    return "failed"


def download(symbol: str, start: date, end: date, raw: Path, workers: int = 4) -> dict:
    jobs = []
    d = start
    while d <= end:
        if d.weekday() != 5:           # Saturday has no gold trading in UTC
            for side in ("BID", "ASK"):
                url = URL.format(sym=symbol, y=d.year, m=d.month - 1, d=d.day, side=side)   # month is 0-based
                jobs.append((url, raw / f"{d:%Y}" / f"{d:%Y-%m-%d}_{side}.bi5"))
        d += timedelta(days=1)
    stats: dict[str, int] = {}
    with ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(lambda j: _fetch(*j), jobs), 1):
            stats[res] = stats.get(res, 0) + 1
            if i % 50 == 0:
                print(f"{i}/{len(jobs)} {stats}", flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", required=True)
    ap.add_argument("--to", dest="end", required=True)
    ap.add_argument("--symbol", default="XAUUSD")
    ap.add_argument("--out", default="data/history/dukascopy")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--delay", type=float, default=DELAY)
    a = ap.parse_args()
    globals()["DELAY"] = a.delay
    out = Path(a.out)
    stats = download(a.symbol, date.fromisoformat(a.start), date.fromisoformat(a.end), out / "raw", a.workers)
    print("download:", stats)
    if stats.get("failed"):
        print("some files failed; run again to retry (cached files are skipped)")
    df = build_parquet(out / "raw", out / f"{a.symbol}_M1.parquet")
    print(f"built {len(df)} bars {df.index[0]} .. {df.index[-1]}")


if __name__ == "__main__":
    main()

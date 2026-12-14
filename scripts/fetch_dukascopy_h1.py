"""Fetch Dukascopy XAUUSD 1-hour BID candles (monthly .bi5 files) and save as H1 parquet
in broker server time (NY+7), same columns as the M1 files (open high low close).

  python scripts/fetch_dukascopy_h1.py --from 2010 --to 2021 --out data/history/dukascopy/XAUUSD_H1_2010_2021.parquet
Used for long-horizon trend tests (H4/D1); raw files cached in data/history/dukascopy/raw_h1."""
import argparse, lzma, sys, time, urllib.request, urllib.error
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from feeds.history import REC, SCALE, utc_to_server  # noqa: E402

URL = "https://datafeed.dukascopy.com/datafeed/XAUUSD/{y}/{m:02d}/BID_candles_hour_1.bi5"  # month 0-based

def fetch(y, m, raw):
    dest = raw / f"{y}-{m + 1:02d}_BID_h1.bi5"
    if dest.exists(): return dest.read_bytes()
    for a in range(6):
        time.sleep(0.5)
        try:
            req = urllib.request.Request(URL.format(y=y, m=m), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=90) as r: data = r.read()
            raw.mkdir(parents=True, exist_ok=True); dest.write_bytes(data); return data
        except urllib.error.HTTPError as e:
            if e.code == 404: return b""
            time.sleep(5 * 2 ** a)
        except Exception:
            time.sleep(2 ** a)
    raise SystemExit(f"failed {y}-{m + 1}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="y0", type=int, required=True)
    ap.add_argument("--to", dest="y1", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); raw = Path("data/history/dukascopy/raw_h1"); rows = []
    for y in range(a.y0, a.y1 + 1):
        for m in range(12):
            blob = fetch(y, m, raw)
            if not blob: continue
            buf = lzma.decompress(blob); start = pd.Timestamp(y, m + 1, 1)
            for k in range(0, len(buf), REC.size):
                s, o, c, l, h, v = REC.unpack_from(buf, k)
                rows.append((start + pd.Timedelta(seconds=s), o, h, l, c, v))
        print(y, len(rows), flush=True)
    sc = SCALE["XAUUSD"]
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
    for col in ("open", "high", "low", "close"): df[col] /= sc
    df = df[df.volume > 0]
    df.index = utc_to_server(pd.DatetimeIndex(df.pop("time"))); df.index.name = "time"
    df.to_parquet(a.out); print(f"saved {len(df)} bars {df.index[0]} .. {df.index[-1]}")

if __name__ == "__main__":
    main()

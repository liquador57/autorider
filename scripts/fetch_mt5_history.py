"""Fetch multi-year XAUUSD M1 from the HFM MT5 terminal (read-only) into one parquet.

Needs MT5 Tools > Options > Charts > Max bars in chart = Unlimited (else MT5 caps at 100k bars).

  python scripts/fetch_mt5_history.py --from 2021-01-01 --to 2026-11-20 --out data/history/mt5/XAUUSD_M1.parquet

Layout = feeds/mt5_data.py: server time, bid OHLC, `spread` = MT5 bar spread in $ (the bar minimum).
Prints a gap report (weekday gaps > 30 min outside the daily break).
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from feeds.mt5_data import fetch_m1  # noqa: E402


def gap_report(m1: pd.DataFrame, min_gap="30min") -> pd.DataFrame:
    idx = m1.index.to_series()
    gap = idx.diff()
    big = gap[gap > pd.Timedelta(min_gap)]
    prev = idx.shift()[big.index]
    rows = pd.DataFrame({"from": prev, "to": big.index, "gap": big})
    weekend = (rows["from"].dt.weekday >= 4) & (rows["to"].dt.weekday == 0)     # Fri close -> Mon open
    return rows[~weekend]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", required=True)
    ap.add_argument("--to", dest="end", required=True)
    ap.add_argument("--symbol", default="XAUUSD")
    ap.add_argument("--out", default="data/history/mt5/XAUUSD_M1.parquet")
    a = ap.parse_args()
    import MetaTrader5 as mt5
    if not mt5.initialize():
        raise SystemExit(f"MT5 not reachable: {mt5.last_error()}")
    print("maxbars:", mt5.terminal_info().maxbars)
    parts = []
    for y in range(int(a.start[:4]), int(a.end[:4]) + 1):
        s = max(datetime.fromisoformat(a.start), datetime(y, 1, 1))
        e = min(datetime.fromisoformat(a.end), datetime(y + 1, 1, 1))
        df = fetch_m1(a.symbol, s, e)
        print(f"{y}: {len(df)} bars")
        parts.append(df)
    m1 = pd.concat(parts)
    m1 = m1[~m1.index.duplicated(keep="last")].sort_index()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    m1.to_parquet(out)
    print(f"{len(m1)} bars {m1.index[0]} .. {m1.index[-1]} -> {out}")
    g = gap_report(m1)
    print(f"weekday gaps > 30 min: {len(g)}; > 3 h: {(g['gap'] > pd.Timedelta('3h')).sum()}")
    print(g.sort_values("gap", ascending=False).head(15).to_string())


if __name__ == "__main__":
    main()

"""Fast mode vs SLOW full-tick mode on the same window (engine, real costs, R per trade).

  python scripts/tick_check.py --from 2026-08-07 --to 2026-11-16 --strategy tl1 --set TL1_ENTRY=limit --set TL1_LOOKBACK=60

Fast = default engine (M1 bars; unclear bars replayed in tick order). Slow = BT_TICK_FULL: every M1 bar with an
order or trade open is replayed along its Dukascopy tick path (levels from the HFM bar). Tick hours for the whole
window are downloaded first (cached in data/cache/ticks_raw). Balance $1M so lot rounding never blocks a trade.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.quant_check import WARMUP, _parse_set  # noqa: E402

HIST = "data/history/mt5/XAUUSD_M1.parquet"


def _chunk(job):
    start, end, strategy, overrides, slow = job
    from backtest.engine import run_backtest
    from config import load
    from feeds.history import d1_from_m1, load_history_m1
    from run_backtest import OFFLINE_SPEC
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    full = load_history_m1(HIST, start - pd.Timedelta(days=400), end)
    s = load(BIAS_MODE="both", STRATEGY=strategy, BT_TICK_FULL=slow, BT_TICK_FETCH=False, **overrides)
    m1 = full.loc[start - WARMUP: end - pd.Timedelta(minutes=1)]
    t0 = time.time()
    res = run_backtest(m1, d1_from_m1(full), OFFLINE_SPEC, s, lambda d: "both", start_balance=1_000_000.0)
    return [asdict(t) for t in res.trades if start <= t.opened < end], time.time() - t0


def run_mode(a, overrides, slow):
    edges = list(pd.date_range(a.start, a.end, freq="MS"))
    edges = [pd.Timestamp(a.start)] + [e for e in edges if e > pd.Timestamp(a.start)] + [pd.Timestamp(a.end)]
    jobs = [(str(s), str(e), a.strategy, overrides, slow) for s, e in zip(edges[:-1], edges[1:]) if s < e]
    with ProcessPoolExecutor(a.workers) as ex:
        parts = list(ex.map(_chunk, jobs))
    rows = [r for p, _ in parts for r in p]
    return (pd.DataFrame(rows).sort_values("opened") if rows else pd.DataFrame()), sum(sec for _, sec in parts)


def stats(df):
    if df.empty:
        return {"trades": 0}
    r = df["r"]
    return {"trades": len(r), "win%": round(100 * (r > 0).mean(), 1), "R": round(r.sum(), 2),
            "avgR": round(r.mean(), 3), "PF": round(r[r > 0].sum() / -r[r < 0].sum(), 2) if (r < 0).any() else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from", dest="start", required=True)
    p.add_argument("--to", dest="end", required=True)
    p.add_argument("--strategy", default="snr1")
    p.add_argument("--set", action="append")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--fetch-workers", type=int, default=8)
    p.add_argument("--out")
    a = p.parse_args()
    from backtest.ticks import prefetch_raw
    print("tick download:", prefetch_raw(pd.Timestamp(a.start), a.end, workers=a.fetch_workers), flush=True)
    overrides = _parse_set(a.set)
    fast, t_fast = run_mode(a, overrides, slow=False)
    slow, t_slow = run_mode(a, overrides, slow=True)
    print(f"fast: {stats(fast)}  cpu {t_fast:.0f}s")
    print(f"slow: {stats(slow)}  cpu {t_slow:.0f}s")
    if not fast.empty and not slow.empty:
        m = fast.merge(slow, on="opened", how="outer", suffixes=("_f", "_s"), indicator=True)
        both = m[m["_merge"] == "both"]
        diff = both[(both["r_f"] - both["r_s"]).abs() > 1e-6]
        print(f"same trades: {len(both)}; only fast: {(m['_merge'] == 'left_only').sum()}; "
              f"only slow: {(m['_merge'] == 'right_only').sum()}; outcome changed: {len(diff)} "
              f"(R {diff['r_f'].sum():+.2f} -> {diff['r_s'].sum():+.2f})")
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        fast.to_csv(out / "fast.csv", index=False)
        slow.to_csv(out / "slow.csv", index=False)


if __name__ == "__main__":
    main()

"""Multi-year backtest in parallel chunks + robustness stats (Monte Carlo, bootstrap, t-test, walk-forward).

  # run SNR1.1 (live config) over the offline history, half-year chunks in parallel
  python scripts/quant_check.py run --history data/history/dukascopy/XAUUSD_M1.parquet \
      --from 2022-01-01 --to 2026-11-19 --out reports/quant/base
  # extra settings: --set SNR1_LOOKBACK=80 --set ZB_TREND_EMA=0 ; --no-costs
  python scripts/quant_check.py stats reports/quant/base/trades.csv
  python scripts/quant_check.py walkforward reports/quant/grid --train 12 --test 6

Chunks: each half-year runs with a 45-day warm-up (trades opened in the warm-up are dropped) and
the D1 built from M1 with 400 days of history (zone bounce EMA). Equity / drawdown in `stats` are
rebuilt from R: each trade compounds balance by r x risk % of its slot (SNR1 3%, zone bounce 1%).
"""
import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

WARMUP = pd.Timedelta(days=45)
DOLLAR_PARAMS = ("SNR1_PULLBACK_TOL", "SNR1_ZONE_WIDTH", "ZB_STOP_BUFFER")   # fixed-$ settings tuned at ~$4,300 gold
SLOT_NAMES = {"both": "SNR1", "zb": "zone bounce", "main": "main"}


# ------------------------------------------------------------------ running
def _parse_set(items) -> dict:
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def _chunk(job) -> list[dict]:
    path, start, end, strategy, overrides, no_costs, scale_ref = job
    from backtest.engine import run_backtest
    from config import load
    from feeds.history import d1_from_m1, load_history_m1
    from run_backtest import OFFLINE_SPEC
    extra = dict(overrides)
    if no_costs:
        extra.update(COST_SPREAD_BY_HOUR=(), COST_SLIPPAGE=0.0, COST_SWAP_LONG=0.0, COST_SWAP_SHORT=0.0)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    full = load_history_m1(path, start - pd.Timedelta(days=400), end)
    if scale_ref:   # $ settings scaled by gold price at chunk start (warm-up start: no look-ahead)
        k = float(full.loc[:start - WARMUP]["close"].iloc[-1]) / scale_ref
        for name in DOLLAR_PARAMS:
            extra.setdefault(name, round(getattr(load(), name) * k, 2))
    s = load(BIAS_MODE="both", STRATEGY=strategy, **extra)
    m1 = full.loc[start - WARMUP: end - pd.Timedelta(minutes=1)]
    res = run_backtest(m1, d1_from_m1(full), OFFLINE_SPEC, s, lambda d: "both", start_balance=1000.0)
    return [asdict(t) for t in res.trades if start <= t.opened < end]


def run(a) -> Path:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    edges = list(pd.date_range(a.start, a.end, freq=f"{a.chunk_months}MS"))
    if not edges or edges[0] > pd.Timestamp(a.start):
        edges.insert(0, pd.Timestamp(a.start))
    edges.append(pd.Timestamp(a.end))
    overrides = _parse_set(a.set)
    jobs = [(a.history, str(s), str(e), a.strategy, overrides, a.no_costs, a.scale_ref)
            for s, e in zip(edges[:-1], edges[1:]) if s < e]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for part in ex.map(_chunk, jobs) for r in part]
    df = pd.DataFrame(rows).sort_values("opened") if rows else pd.DataFrame()
    df.to_csv(out / "trades.csv", index=False)
    (out / "config.json").write_text(json.dumps({"from": a.start, "to": a.end, "strategy": a.strategy,
                                                 "set": overrides, "no_costs": a.no_costs,
                                                 "scale_ref": a.scale_ref}, indent=1))
    print(f"{len(df)} trades -> {out / 'trades.csv'}")
    return out


# ------------------------------------------------------------------ stats
def load_trades(path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["opened", "closed"])
    return df.sort_values("opened").reset_index(drop=True)


def risk_of(slot: str, snr1=0.03, zb=0.01) -> float:
    return zb if slot == "zb" else snr1


def equity_from_r(rs, risks, start=1000.0) -> np.ndarray:
    return start * np.cumprod(1 + np.asarray(rs) * np.asarray(risks))


def max_dd(eq: np.ndarray, start=1000.0) -> float:
    eq = np.concatenate([[start], eq])
    peak = np.maximum.accumulate(eq)
    return float(((peak - eq) / peak).max() * 100)


def basic(df: pd.DataFrame) -> dict:
    r = df["r"].to_numpy()
    if not len(r):
        return {"trades": 0}
    eq = equity_from_r(r, [risk_of(s) for s in df["slot"]])
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    return {"trades": len(r), "win%": round(100 * (r > 0).mean(), 1), "R": round(r.sum(), 1),
            "avgR": round(r.mean(), 3), "PF": round(gains / losses, 2) if losses else float("inf"),
            "ret%": round((eq[-1] / 1000 - 1) * 100, 1), "maxDD%": round(max_dd(eq), 1)}


def t_test(r: np.ndarray) -> tuple[float, float]:
    """One-sided t-test mean > 0 (normal tail; n is large)."""
    t = r.mean() / (r.std(ddof=1) / math.sqrt(len(r)))
    return t, 0.5 * math.erfc(t / math.sqrt(2))


def stats(a):
    df = load_trades(a.trades)
    rng = np.random.default_rng(7)
    print(f"File: {a.trades}")
    print("\nOverall:", basic(df))
    print("\nBy year:")
    print(pd.DataFrame({y: basic(g) for y, g in df.groupby(df["opened"].dt.year)}).T.to_string())
    print("\nBy slot:")
    print(pd.DataFrame({SLOT_NAMES.get(k, k): basic(g) for k, g in df.groupby("slot")}).T.to_string())
    for k, g in df.groupby("slot"):
        print(f"  {SLOT_NAMES.get(k, k)} by year R:",
              {int(y): round(x["r"].sum(), 1) for y, x in g.groupby(g["opened"].dt.year)})

    r = df["r"].to_numpy()
    risks = np.array([risk_of(s) for s in df["slot"]])
    # Monte Carlo of trade order
    dds = np.array([max_dd(equity_from_r(r[p], risks[p])) for p in (rng.permutation(len(r)) for _ in range(a.sims))])
    print(f"\nMonte Carlo ({a.sims} shuffles of trade order), max DD %: "
          f"median {np.median(dds):.1f}, p90 {np.percentile(dds, 90):.1f}, p95 {np.percentile(dds, 95):.1f}, "
          f"p99 {np.percentile(dds, 99):.1f}; actual {max_dd(equity_from_r(r, risks)):.1f}")
    # bootstrap of mean R
    means = np.array([r[rng.integers(0, len(r), len(r))].mean() for _ in range(a.sims)])
    t, p = t_test(r)
    print(f"Mean R {r.mean():.3f}; bootstrap 95% CI [{np.percentile(means, 2.5):.3f}, "
          f"{np.percentile(means, 97.5):.3f}], P(mean<=0) {np.mean(means <= 0):.4f}; t = {t:.2f}, p = {p:.4f}")
    for k, g in df.groupby("slot"):
        rr = g["r"].to_numpy()
        if len(rr) > 2:
            tk, pk = t_test(rr)
            print(f"  {SLOT_NAMES.get(k, k)}: mean R {rr.mean():.3f}, t = {tk:.2f}, p = {pk:.4f}")
    # without the best trades
    top = np.sort(r)[::-1]
    print("Total R without top 5 / 10 / 20 trades:",
          [round(r.sum() - top[:n].sum(), 1) for n in (5, 10, 20)])


def walkforward(a):
    """Rolling: choose the config with the best in-sample total R, trade it out-of-sample."""
    runs = {p.parent.name: load_trades(p) for p in sorted(Path(a.grid).glob("*/trades.csv"))}
    first = min(d["opened"].min() for d in runs.values())
    last = max(d["opened"].max() for d in runs.values())
    start = first.normalize().replace(day=1)
    picked, rows = [], []
    t0 = start
    while t0 + pd.DateOffset(months=a.train) < last:
        t1 = t0 + pd.DateOffset(months=a.train)
        t2 = t1 + pd.DateOffset(months=a.test)
        ins = {k: d[(d.opened >= t0) & (d.opened < t1)]["r"].sum() for k, d in runs.items()}
        best = max(ins, key=ins.get)
        d = runs[best]
        oos = d[(d.opened >= t1) & (d.opened < t2)]
        picked.append(oos)
        base = runs.get(a.base)
        base_oos = base[(base.opened >= t1) & (base.opened < t2)]["r"].sum() if base is not None else float("nan")
        rows.append({"test": f"{t1:%Y-%m}..{(t2 - pd.Timedelta(days=1)):%Y-%m}", "pick": best,
                     "IS R": round(ins[best], 1), "OOS R": round(oos["r"].sum(), 1),
                     f"{a.base} OOS R": round(base_oos, 1)})
        t0 = t0 + pd.DateOffset(months=a.test)
    print(pd.DataFrame(rows).to_string(index=False))
    wf = pd.concat(picked)
    print("\nWalk-forward stitched OOS:", basic(wf))
    if a.base in runs:
        b = runs[a.base]
        print(f"Fixed '{a.base}' same period:", basic(b[b.opened >= wf.opened.min()]))
    print("Per config, full period:")
    print(pd.DataFrame({k: basic(d) for k, d in runs.items()}).T.to_string())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--history", required=True)
    r.add_argument("--from", dest="start", required=True)
    r.add_argument("--to", dest="end", required=True)
    r.add_argument("--strategy", default="snr1.1")
    r.add_argument("--set", action="append")
    r.add_argument("--no-costs", action="store_true")
    r.add_argument("--scale-ref", type=float, default=0.0,
                   help="scale fixed-$ settings by price/this (e.g. 4300); 0 = off")
    r.add_argument("--chunk-months", type=int, default=6)
    r.add_argument("--workers", type=int, default=10)
    r.add_argument("--out", required=True)
    s = sub.add_parser("stats")
    s.add_argument("trades")
    s.add_argument("--sims", type=int, default=10000)
    w = sub.add_parser("walkforward")
    w.add_argument("grid")
    w.add_argument("--train", type=int, default=12)
    w.add_argument("--test", type=int, default=6)
    w.add_argument("--base", default="base")
    a = ap.parse_args()
    {"run": run, "stats": stats, "walkforward": walkforward}[a.cmd](a)


if __name__ == "__main__":
    main()

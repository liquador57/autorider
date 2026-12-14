"""SNR1 trades on tick paths: what price does after entry, and exit rules replayed tick by tick.

  python scripts/snr1_ticks.py study --trades reports/quant/snr1-confirm-true/trades.csv --out reports/snr1_ticks
  python scripts/snr1_ticks.py grid  --trades reports/quant/snr1-confirm-true/trades.csv --out reports/snr1_ticks

Entries come from an engine run. Each M1 bar is replaced by its Dukascopy tick path mapped onto the HFM bar
(backtest.ticks.minute_points); bars without ticks fall back to adverse-extreme-first. Shorts trade on the ask.
Costs as the engine: $0.10 slippage on non-target exits, long swap -$60/lot/night (Wed x3).
Ticks must be cached first (data/cache/ticks_raw); nothing is downloaded here.
"""
import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HIST = "data/history/mt5/XAUUSD_M1.parquet"
SLIP, SWAP_LONG, CONTRACT = 0.10, -60.0, 100.0
MAX_DAYS = 5
_M1 = None


def _init(start, end):
    global _M1
    from backtest.engine import apply_spread_table
    from config import load
    from feeds.history import load_history_m1
    m1 = apply_spread_table(load_history_m1(HIST, pd.Timestamp(start), pd.Timestamp(end)), load(STRATEGY="snr1"))
    _M1 = (m1.index, *(m1[c].to_numpy() for c in ("open", "high", "low", "close", "spread")))


def bars(opened, long: bool):
    """(close time, bid path points, spread) per M1 bar from the fill bar on."""
    from backtest.ticks import minute_points
    idx, o, h, l, c, spr = _M1
    i = idx.searchsorted(opened) - 1
    stop_at = opened + pd.Timedelta(days=MAX_DAYS)
    while i < len(idx) and idx[i] < stop_at:
        pts = minute_points(idx[i], o[i], h[i], l[i], c[i], fetch=False)
        ticks = pts is not None
        if pts is None:                       # no ticks: adverse extreme first
            pts = [o[i], l[i], h[i], c[i]] if long else [o[i], h[i], l[i], c[i]]
        yield idx[i] + pd.Timedelta(minutes=1), pts, spr[i], ticks
        i += 1


def plan_of(tr):
    from core.risk import OrderPlan
    tp2 = None if pd.isna(tr.tp2) else float(tr.tp2)
    return OrderPlan(tr.direction, float(tr.entry), float(tr.stop), float(tr.tp1), tp2, float(tr.lots), 0.0)


# ------------------------------------------------------------------ study: price behaviour in R
def study_one(tr) -> dict:
    p = plan_of(tr)
    long = p.direction == "long"
    sign, risk = (1 if long else -1), abs(p.entry - p.stop)
    tp1_r = sign * (p.tp1 - p.entry) / risk
    mfe = mae = 0.0
    hit_stop = hit_tp1 = None
    mfe_before_stop = mae_before_tp1 = None
    after_stop_max = None          # best R reached within 4h after the stop
    t_mfe = None
    r_at = {}
    n_tick = n_bar = 0
    first = None
    for t, pts, spr, ticks in bars(tr.opened, long):
        first = first or t
        n_tick += ticks
        n_bar += 1
        off = 0.0 if long else spr
        xs = [sign * (x + off - p.entry) / risk for x in pts]
        mins = (t - first).total_seconds() / 60
        for x in xs:
            if hit_stop is None and hit_tp1 is None:
                if x <= -1.0:
                    hit_stop, mfe_before_stop = t, mfe
                    after_stop_max = -1.0
                    continue
                if x >= tp1_r:
                    hit_tp1, mae_before_tp1 = t, mae
                if x > mfe:
                    mfe, t_mfe = x, mins
                mae = min(mae, x)
            elif hit_stop is not None:
                after_stop_max = max(after_stop_max, x)
        for m in (5, 15, 30, 60, 120):
            if m not in r_at and mins >= m and hit_stop is None and hit_tp1 is None:
                r_at[m] = xs[-1]
        if hit_tp1 is not None:
            break
        if hit_stop is not None and t - hit_stop >= pd.Timedelta(hours=4):
            break
    return {"opened": tr.opened, "dir": p.direction, "risk$": risk, "tp1_r": tp1_r,
            "win": hit_tp1 is not None, "loss": hit_stop is not None,
            "mfe": mfe if hit_stop is None else mfe_before_stop, "mae_before_tp1": mae_before_tp1,
            "min_to_mfe": t_mfe, "after_stop_max": after_stop_max,
            "after_stop_tp1": after_stop_max is not None and after_stop_max >= tp1_r,
            **{f"r_{m}m": r_at.get(m) for m in (5, 15, 30, 60, 120)}, "tick_share": n_tick / max(n_bar, 1)}


def _study_chunk(rows):
    return [study_one(tr) for tr in rows]


# ------------------------------------------------------------------ grid: exit rules on tick paths
def replay_one(tr, rule: dict) -> float:
    from backtest.engine import rollovers
    from core.trade import TradeState
    from dataclasses import replace
    p = plan_of(tr)
    m = rule.get("stop_mult", 1.0)            # wider/narrower stop, same targets, same $ risk (lots / m)
    if m != 1.0:
        p = replace(p, stop=p.entry - m * (p.entry - p.stop), lots=round(p.lots / m, 2))
    long = p.direction == "long"
    sign, risk = (1 if long else -1), abs(p.entry - p.stop)
    kw = {}
    if rule.get("trig_r") or rule.get("trig_tp1"):
        tp = p.entry + (sign * rule["trig_r"] * risk if rule.get("trig_r") else rule["trig_tp1"] * (p.tp1 - p.entry))
        kw = {"be_trigger": tp, "be_stop": p.entry + sign * (rule.get("lock_r", 0) * risk + rule.get("lock_usd", 0))}
    frac = 1 / 3 if rule.get("partial", True) else 0.0
    st = TradeState(p, tr.opened, can_split=frac <= 0 or p.lots * frac >= 0.01 - 1e-9, close_fraction=frac, **kw)
    time_stop = rule.get("time_min")          # close at market if not at time_r after N minutes
    t0 = None
    last = p.entry
    for t, pts, spr, _ in bars(tr.opened, long):
        t0 = t0 or t
        off = 0.0 if long else spr
        for a, b in zip(pts[:-1], pts[1:]):
            if st.closed:
                break
            st.on_bar(max(a, b) + off, min(a, b) + off, t)
        last = pts[-1] + off
        if st.closed:
            break
        if time_stop and not st.tp1_done and (t - t0).total_seconds() / 60 >= time_stop:
            time_stop = None                   # one check, at N minutes
            if sign * (last - p.entry) / risk < rule.get("time_r", 0.0):
                st.force_close(last, t)
                break
    if not st.closed:
        st.force_close(last, t)
    r = st.realized_r()
    targets = {p.tp1} | ({p.tp2} if p.tp2 is not None else set())
    r -= SLIP * sum(f for f, px in st._fills if px not in targets) / risk
    if long:
        r += SWAP_LONG * rollovers(tr.opened, st.closed_at, 2) / (risk * CONTRACT)
    return r


def _grid_chunk(args):
    rows, rules = args
    return np.array([[replay_one(tr, r) for r in rules] for tr in rows])


def summary(r: np.ndarray, years: np.ndarray) -> dict:
    eq = 1000 * np.cumprod(1 + 0.03 * r)
    peak = np.maximum.accumulate(np.r_[1000, eq])[1:]
    by_year = pd.Series(r).groupby(years).sum()
    losses = -r[r < 0].sum()
    return {"R": round(r.sum(), 1), "win%": round(100 * (r > 0).mean(), 1),
            "PF": round(r[r > 0].sum() / losses, 2) if losses else np.inf,
            "maxDD%": round(100 * (1 - eq / peak).max(), 1), "years+": int((by_year > 0).sum()),
            **{f"R_{y}": round(v, 1) for y, v in by_year.items()}}


from types import SimpleNamespace  # noqa: E402  (picklable rows for the process pool)


def _chunks(trades, n):
    rows = [SimpleNamespace(**r) for r in trades.to_dict("records")]
    k = int(np.ceil(len(rows) / n))
    return [rows[i:i + k] for i in range(0, len(rows), k)]


def _pool(trades, workers):
    start = trades["opened"].min().normalize() - pd.Timedelta(days=1)
    end = trades["closed"].max().normalize() + pd.Timedelta(days=MAX_DAYS + 3)
    return ProcessPoolExecutor(workers, initializer=_init, initargs=(start, end))


def load_rules(path):
    import json
    return json.loads(Path(path).read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["study", "grid"])
    ap.add_argument("--trades", required=True)
    ap.add_argument("--out", default="reports/snr1_ticks")
    ap.add_argument("--rules", help="JSON list of {name, ...} rules (grid)")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    trades = pd.read_csv(a.trades, parse_dates=["opened", "closed"]).sort_values("opened").reset_index(drop=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    chunks = _chunks(trades, a.workers * 3)
    with _pool(trades, a.workers) as ex:
        if a.cmd == "study":
            df = pd.DataFrame([r for part in ex.map(_study_chunk, chunks) for r in part])
            df.to_csv(out / "study.csv", index=False)
            print(f"{len(df)} trades, tick coverage {df['tick_share'].mean():.0%}")
            return
        rules = load_rules(a.rules)
        res = np.vstack(list(ex.map(_grid_chunk, [(c, rules) for c in chunks])))
    years = trades["opened"].dt.year.to_numpy()
    df = pd.DataFrame([{"rule": r["name"], **summary(res[:, j], years)} for j, r in enumerate(rules)])
    df = df.sort_values("R", ascending=False)
    df.to_csv(out / f"grid_{Path(a.rules).stem}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()

"""Breakeven grid for SNR1: replay the exits of a fixed trade list under different breakeven rules.

  python scripts/be_grid.py --trades reports/quant/snr1-confirm-true/trades.csv --out reports/be_grid

Entries come from a real engine run (quant_check); only the exit rule changes. Each trade is walked on M1
with core.trade.TradeState like backtest/engine.py: fill bar = stop only, stop wins ties (no tick replay),
shorts exit on the ask, $0.10 slippage on stop / BE exits, long swap. Trades that the engine skipped because
the slot was busy are not added back, so this ranks rules; confirm the best ones with quant_check.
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
TRIGGERS = (("0.5R", 0.5, 0.0), ("1R", 1.0, 0.0), ("1.5R", 1.5, 0.0), ("half TP1", 0.0, 0.5))
LOCKS = (("entry", 0.0, 0.0), ("entry+costs", 0.0, 0.46), ("+0.25R", 0.25, 0.0),
         ("-0.25R", -0.25, 0.0), ("-0.5R", -0.5, 0.0))
SLIP, SWAP_LONG, CONTRACT = 0.10, -60.0, 100.0

_M1 = None


def _init(start, end):
    global _M1
    from backtest.engine import apply_spread_table
    from config import load
    from feeds.history import load_history_m1
    m1 = apply_spread_table(load_history_m1(HIST, pd.Timestamp(start), pd.Timestamp(end)), load(STRATEGY="snr1"))
    _M1 = (m1.index, m1["high"].to_numpy(), m1["low"].to_numpy(), m1["spread"].to_numpy())


def replay(trades: pd.DataFrame, trig, lock, partial: bool) -> np.ndarray:
    from backtest.engine import rollovers
    from core.risk import OrderPlan
    from core.trade import TradeState
    idx, hi, lo, spr = _M1
    out = np.empty(len(trades))
    for k, tr in enumerate(trades.itertuples(index=False)):
        tp2 = None if pd.isna(tr.tp2) else float(tr.tp2)
        plan = OrderPlan(tr.direction, float(tr.entry), float(tr.stop), float(tr.tp1), tp2, float(tr.lots), 0.0)
        long, sign = tr.direction == "long", (1 if tr.direction == "long" else -1)
        risk = abs(plan.entry - plan.stop)
        kw = {}
        _, r_trig, f_trig = trig
        if r_trig or f_trig:
            t_px = plan.entry + (sign * r_trig * risk if r_trig else f_trig * (plan.tp1 - plan.entry))
            kw = {"be_trigger": t_px, "be_stop": plan.entry + sign * (lock[1] * risk + lock[2])}
        frac = 1 / 3 if partial else 0.0
        st = TradeState(plan, tr.opened, can_split=frac <= 0 or plan.lots * frac >= 0.01 - 1e-9,
                        close_fraction=frac, **kw)
        i = idx.searchsorted(tr.opened) - 1                      # fill bar (opened = its close time)
        h, l, s = hi[i], lo[i], spr[i]
        if long:
            st.on_bar(min(h, plan.entry), l, tr.opened)
        else:
            st.on_bar(h + s, max(l + s, plan.entry), tr.opened)
        i += 1
        while not st.closed and i < len(idx):
            t = idx[i] + pd.Timedelta(minutes=1)
            h, l, s = hi[i], lo[i], spr[i]
            st.on_bar(h, l, t) if long else st.on_bar(h + s, l + s, t)
            i += 1
        if not st.closed:
            st.force_close(float(lo[-1]), idx[-1])
        r = st.realized_r()
        targets = {plan.tp1} | ({tp2} if tp2 is not None else set())
        r -= SLIP * sum(f for f, px in st._fills if px not in targets) / risk
        if long:
            r += SWAP_LONG * rollovers(tr.opened, st.closed_at, 2) / (risk * CONTRACT)
        out[k] = r
    return out


def _job(args):
    trades, name, trig, lock, partial = args
    return name, replay(trades, trig, lock, partial)


def summary(r: np.ndarray, years: pd.Series) -> dict:
    eq = 1000 * np.cumprod(1 + 0.03 * r)
    peak = np.maximum.accumulate(np.r_[1000, eq])[1:]
    wins, losses = r[r > 0].sum(), -r[r < 0].sum()
    by_year = pd.Series(r).groupby(years.to_numpy()).sum()
    return {"trades": len(r), "win%": round(100 * (r > 0).mean(), 1), "R": round(r.sum(), 1),
            "PF": round(wins / losses, 2) if losses else np.inf, "maxDD%": round(100 * (1 - eq / peak).max(), 1),
            "R_2026": round(by_year.get(2026, 0.0), 1), "years+": int((by_year > 0).sum()),
            **{f"R_{y}": round(v, 1) for y, v in by_year.items() if y != 2026}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", required=True)
    ap.add_argument("--out", default="reports/be_grid")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    trades = pd.read_csv(a.trades, parse_dates=["opened", "closed"]).sort_values("opened").reset_index(drop=True)
    start = trades["opened"].min().normalize() - pd.Timedelta(days=1)
    end = trades["closed"].max().normalize() + pd.Timedelta(days=3)
    jobs = []
    for partial in (True, False):
        p = "partial" if partial else "no partial"
        jobs.append((trades, f"{p} | TP1 only (now)" if partial else f"{p} | TP1 only", ("off", 0.0, 0.0),
                     ("", 0.0, 0.0), partial))
        for trig, lock in itertools.product(TRIGGERS, LOCKS):
            jobs.append((trades, f"{p} | {trig[0]} -> {lock[0]}", trig, lock, partial))
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(start, end)) as ex:
        res = dict(ex.map(_job, jobs))
    years = trades["opened"].dt.year
    rows = [{"variant": n, **summary(r, years)} for n, r in res.items()]
    df = pd.DataFrame(rows).sort_values("R", ascending=False)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "grid.csv", index=False)
    print(f"engine csv R {trades['r'].sum():.1f} vs replay of current rule "
          f"{res['partial | TP1 only (now)'].sum():.1f}")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 100):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()

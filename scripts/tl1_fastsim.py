"""Fast grid simulator for TL1 limit-at-line mode (docs/superpowers/specs/2026-11-23-tl1-limit-design.md).

  python scripts/tl1_fastsim.py prep --from 2021-01-01 --to 2026-11-20      # trendline per 5M bar (parallel, cached)
  python scripts/tl1_fastsim.py grid --from 2021-03-15 --to 2026-11-20 --out reports/tl1_grid
  python scripts/tl1_fastsim.py one --from 2026-08-07 --to 2026-11-16 --stop-atr 0.25 --rr 2 --be 0 --hours all

The expensive part (trend_and_line on every 5M bar) runs once and is cached; each variant then walks the
5M bars and finds fills/exits on M1 with numpy, mirroring backtest/engine.py (fill bar = stop only, stop wins
ties, limits dropped at the broker-day end, costs = spread table + $0.10 slippage on stop/BE exits + long swap).
Lot sizing is ignored (pure R); `one` vs the real engine is the cross-check.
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
CACHE = Path("data/cache/tl1_lines_{lb}.parquet")
HOURS = {"all": (), "skip_roll": ((1, 23),), "ldn_ny": ((10, 23),), "asia": ((1, 10),),
         "london": ((10, 18),), "ny": ((15, 23),)}
STOP_ATR = (0.25, 0.5, 1.0)
RRS = (1.5, 2.0, 2.5, 3.0, 4.0)
BES = (0.0, 1.0)
OFFSETS = ((0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 0.1), (0.0, 0.25), (0.0, 0.5))   # ($, x ATR)
MIN_STOP, SLIP, SWAP_LONG = 3.0, 0.10, -60.0


def load_m1(start, end):
    from backtest.engine import apply_spread_table
    from config import load
    from feeds.history import load_history_m1
    m1 = load_history_m1(HIST, pd.Timestamp(start), pd.Timestamp(end))
    return apply_spread_table(m1, load(STRATEGY="tl1"))


def _prep_chunk(job):
    m5, lo, hi, lb = job
    from core.tl1 import atr14, line_now
    rows = []
    for i in range(max(lo, lb + 20), hi):
        df = m5.iloc[i - lb - 19: i + 1]
        now = line_now(df, lb, 3)
        if now is None:
            continue
        trend, line, lv, lv_next = now
        rows.append((m5.index[i], 1 if trend == "up" else -1, line.t0.value, line.t1.value, lv, lv_next, atr14(df)))
    return rows


def prep(a):
    from backtest.engine import resample
    m5 = resample(load_m1(a.start, a.end), "5min")
    n, k = len(m5), a.workers * 4
    edges = np.linspace(0, n, k + 1).astype(int)
    jobs = [(m5.iloc[max(0, lo - a.lookback - 40): hi], (lo - max(0, lo - a.lookback - 40)),
             (hi - max(0, lo - a.lookback - 40)), a.lookback) for lo, hi in zip(edges[:-1], edges[1:])]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for part in ex.map(_prep_chunk, jobs) for r in part]
    out = pd.DataFrame(rows, columns=["t", "dir", "t0", "t1", "lv", "lv_next", "atr"]).set_index("t")
    path = Path(str(CACHE).format(lb=a.lookback))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)
    print(f"{len(out)} line rows of {n} 5M bars -> {path}")


# ------------------------------------------------------------------ simulation
class Data:
    def __init__(self, start, end, lookback):
        from backtest.engine import resample
        m1 = load_m1(pd.Timestamp(start) - pd.Timedelta(days=2), end)
        self.t1 = m1.index.values
        self.h, self.l = m1["high"].to_numpy(), m1["low"].to_numpy()
        self.o, self.c = m1["open"].to_numpy(), m1["close"].to_numpy()
        self.spr = m1["spread"].to_numpy()
        m5 = resample(m1, "5min")
        self.m5t = m5.index
        self.close = m5["close"].to_numpy()
        # M1 index range of each 5M bar
        b = np.searchsorted(m1.index.values, m5.index.values)
        self.s = b
        self.e = np.append(b[1:], len(m1))
        lines = pd.read_parquet(Path(str(CACHE).format(lb=lookback))).reindex(m5.index)
        self.dir = lines["dir"].fillna(0).to_numpy().astype(int)
        self.t0, self.t1l = lines["t0"].fillna(0).to_numpy(), lines["t1"].fillna(0).to_numpy()
        self.lv, self.lvn, self.atr = (lines[c].to_numpy() for c in ("lv", "lv_next", "atr"))
        self.date = m5.index.normalize().values
        self.hour = (m5.index + pd.Timedelta("5min")).hour.to_numpy()   # hour of the bar the order is for
        self.first = int(np.searchsorted(m5.index.values, np.datetime64(pd.Timestamp(start))))
        self.last = int(np.searchsorted(m5.index.values, np.datetime64(pd.Timestamp(end))))


def _first(mask):
    i = int(np.argmax(mask))
    return i if mask.size and mask[i] else -1


def _exit(d, j, long, stop, tp, n1):
    """First M1 index > j where stop or tp is hit (stop wins ties). Returns (index, 'stop'|'tp') or (n1-1,'end')."""
    k, w = j + 1, 2000
    while k < n1:
        hi, lo, sp = d.h[k:k + w], d.l[k:k + w], d.spr[k:k + w]
        if long:
            sm, tm = lo <= stop, hi >= tp
        else:
            sm, tm = hi + sp >= stop, lo + sp <= tp
        a, b = _first(sm), _first(tm)
        if a >= 0 and (b < 0 or a <= b):
            return k + a, "stop"
        if b >= 0:
            return k + b, "tp"
        k += w
        w *= 2
    return n1 - 1, "end"


def _nights(o, c):
    from backtest.engine import rollovers
    return rollovers(pd.Timestamp(o), pd.Timestamp(c), 2)


def _bar(d, k):
    return {"open": d.o[k], "high": d.h[k], "low": d.l[k], "close": d.c[k]}


def simulate(d, stop_atr, rr, be, hours, costs=True, off=0.0, off_atr=0.0, resolve=None):
    """resolve(m1_index) -> True (low first) / False / None, for unclear bars (engine BT_TICK_RESOLVE)."""
    from backtest.engine import _target, walk_bar
    from core.risk import OrderPlan
    from core.tl1 import in_hours
    from core.trade import TradeState
    win = HOURS[hours]
    n1, trades, dead, b = len(d.h), [], None, d.first
    while b < d.last - 1:
        if d.dir[b] == 0:
            b += 1
            continue
        long, lv, lvn, c = d.dir[b] == 1, d.lv[b], d.lvn[b], d.close[b]
        line = (d.t0[b], d.t1l[b])
        if (long and c < lv) or (not long and c > lv):
            dead = line
            b += 1
            continue
        sg = 1 if long else -1
        level = lvn + sg * (off + off_atr * d.atr[b])
        if line == dead or not in_hours(int(d.hour[b]), win) or d.date[b + 1] != d.date[b]                 or ((c <= level) if long else (c >= level)):
            b += 1
            continue
        entry = round(level, 2)
        dist = max(stop_atr * d.atr[b], MIN_STOP)
        stop = entry - sg * dist
        s0, e0 = d.s[b + 1], d.e[b + 1]
        fm = (d.l[s0:e0] + d.spr[s0:e0] <= entry) if long else (d.h[s0:e0] >= entry)
        f = _first(fm)
        if f < 0:
            b += 1
            continue
        j = s0 + f
        tp1, tp2 = (entry + sg * be * dist, entry + sg * rr * dist) if be > 0 else (entry + sg * rr * dist, None)
        plan = OrderPlan("long" if long else "short", entry, stop, tp1, tp2, 0.01, rr)
        tr = TradeState(plan, d.t1[j], can_split=True, close_fraction=0.0)
        spr = d.spr[j]
        # fill bar: replay in tick order if the target is also inside it, else stop only (engine rule)
        lf = None
        if resolve is not None and ((d.h[j] >= tp1) if long else (d.l[j] + spr <= tp1)):
            lf = resolve(j)
        if lf is not None:
            walk_bar(tr, _bar(d, j), spr, lf, j, pending=True)
        elif long:
            tr.on_bar(min(d.h[j], entry), d.l[j], j)
        else:
            tr.on_bar(d.h[j] + spr, max(d.l[j] + spr, entry), j)
        x = j
        while not tr.closed:
            k, how = _exit(d, x, long, tr.stop, _target(tr), n1)
            if how == "end":
                tr.force_close(d.c[n1 - 1], n1 - 1)
                k = n1 - 1
                break
            sp = d.spr[k]
            hi, lo = (d.h[k], d.l[k]) if long else (d.h[k] + sp, d.l[k] + sp)
            both = (lo <= tr.stop and hi >= _target(tr)) if long else (hi >= tr.stop and lo <= _target(tr))
            lf = resolve(k) if (both and resolve is not None) else None
            if lf is not None:
                walk_bar(tr, _bar(d, k), sp, lf, k)
            else:
                tr.on_bar(hi, lo, k)
            x = k
        x = tr.closed_at
        r = tr.realized_r()
        opened, closed = d.t1[j] + np.timedelta64(1, "m"), d.t1[x] + np.timedelta64(1, "m")
        if costs:
            targets = {tp1} | ({tp2} if tp2 is not None else set())
            slip_frac = sum(fr for fr, px in tr._fills if px not in targets)
            r -= SLIP * slip_frac / dist
            if long:
                r += SWAP_LONG * _nights(opened, closed) / (100 * dist)
        trades.append((pd.Timestamp(opened), "long" if long else "short", entry, dist, r))
        # back to the 5M bar containing the exit; the machine places again at its close
        b = int(np.searchsorted(d.e, x, side="right"))
    return pd.DataFrame(trades, columns=["opened", "dir", "entry", "dist", "r"])


def summary(tr, risks=(0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09)):
    r = tr["r"].to_numpy() if len(tr) else np.zeros(0)
    out = {"trades": len(r), "win%": round(100 * (r > 0).mean(), 1) if len(r) else 0,
           "R": round(r.sum(), 1), "avgR": round(r.mean(), 3) if len(r) else 0,
           "PF": round(r[r > 0].sum() / -r[r < 0].sum(), 2) if (r < 0).any() else np.inf}
    if len(r):
        yr = tr.groupby(tr["opened"].dt.year)["r"].sum().round(1)
        out.update({f"y{y}": v for y, v in yr.items()})
        out["years+"] = int((yr > 0).sum())
    for p in risks:
        eq = np.cumprod(1 + np.clip(r * p, -1, None)) if len(r) else np.ones(1)
        peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))
        dd = 1 - np.concatenate([[1.0], eq]) / peak
        out[f"ret{int(p * 100)}%"] = round(100 * (eq[-1] - 1), 1)
        out[f"dd{int(p * 100)}%"] = round(100 * dd.max(), 1)
    return out


_D = None


def _init(start, end, lb):
    global _D
    _D = Data(start, end, lb)


def _resolver(mode, need):
    """mode none: old rule; record: collect unclear bars (answer None); cache: ticks from cache only."""
    if mode == "none":
        return None
    if mode == "record":
        return lambda k: need.add(int(k)) or None
    from backtest.ticks import low_first
    return lambda k: low_first(pd.Timestamp(_D.t1[k]), fetch=False)


def _variant(job):
    (k, rr, be, hours, (off, off_atr)), mode = job
    need = set()
    tr = simulate(_D, k, rr, be, hours, off=off, off_atr=off_atr, resolve=_resolver(mode, need))
    row = {"stop_atr": k, "rr": rr, "be": be, "hours": hours, "off$": off, "off_atr": off_atr, **summary(tr)}
    return row, [pd.Timestamp(_D.t1[i]) for i in need]


def grid(a):
    from backtest.ticks import prefetch
    variants = list(itertools.product(STOP_ATR, RRS, BES, HOURS, OFFSETS if a.offsets else ((0.0, 0.0),)))
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.start, a.end, a.lookback)) as ex:
        if a.ticks:
            need = set()
            for _, ts in ex.map(_variant, [(v, "record") for v in variants], chunksize=4):
                need.update(ts)
            print(f"unclear M1 bars: {len(need)}; fetching tick hours ...", flush=True)
            print(prefetch(need, workers=a.fetch_workers), flush=True)
        rows = [r for r, _ in ex.map(_variant, [(v, "cache" if a.ticks else "none") for v in variants], chunksize=4)]
    df = pd.DataFrame(rows).sort_values("R", ascending=False)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "grid.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["stop_atr", "rr", "be", "hours", "off$", "off_atr", "trades", "win%", "R", "avgR", "PF", "years+"] +         [c for c in df.columns if c.startswith("y20")] + ["ret1%", "dd1%", "ret3%", "dd3%"]
    print(df[cols].head(25).to_string(index=False))


def one(a):
    global _D
    from backtest.ticks import prefetch
    _D = Data(a.start, a.end, a.lookback)
    kw = dict(off=a.off, off_atr=a.off_atr)
    if a.ticks:
        need = set()
        simulate(_D, a.stop_atr, a.rr, a.be, a.hours, costs=not a.no_costs, resolve=_resolver("record", need), **kw)
        print("unclear bars", len(need), prefetch([pd.Timestamp(_D.t1[i]) for i in need], workers=a.fetch_workers))
    tr = simulate(_D, a.stop_atr, a.rr, a.be, a.hours, costs=not a.no_costs,
                  resolve=_resolver("cache" if a.ticks else "none", None), **kw)
    if a.csv:
        tr.to_csv(a.csv, index=False)
    print(summary(tr))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prep", "grid", "one"])
    p.add_argument("--from", dest="start", required=True)
    p.add_argument("--to", dest="end", required=True)
    p.add_argument("--lookback", type=int, default=60)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--out", default="reports/tl1_grid")
    p.add_argument("--stop-atr", type=float, default=0.25)
    p.add_argument("--rr", type=float, default=2.0)
    p.add_argument("--be", type=float, default=0.0)
    p.add_argument("--hours", default="all", choices=list(HOURS))
    p.add_argument("--no-costs", action="store_true")
    p.add_argument("--csv")
    p.add_argument("--off", type=float, default=0.0)
    p.add_argument("--off-atr", type=float, default=0.0)
    p.add_argument("--offsets", action="store_true", help="grid: also every TL1 limit offset")
    p.add_argument("--ticks", action="store_true", help="resolve unclear M1 bars with Dukascopy ticks")
    p.add_argument("--fetch-workers", type=int, default=6)
    a = p.parse_args()
    {"prep": prep, "grid": grid, "one": one}[a.cmd](a)

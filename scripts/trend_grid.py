"""Trend-following scenario grid on HFM M1 2021-2026 (resampled), costs + swap, R-based.

Configs fixed in advance (from research report 'Gold bot strategy evidence'):
  entries : H4 Donchian 20/55, D1 Donchian 20/55, D1 TSMOM 63/252-day return sign
  exits   : fixed  = stop 2 ATR, target 3R, max 60 bars
            trail  = stop 2 ATR, then exit on close beyond opposite channel (half entry length; TSMOM 20)
            flip   = stop 2 ATR, then exit when the entry signal reverses
  sides   : both / long only
  swap    : long $0 or $0.71 per oz per night (Wed rollover x3), short $0
Fills: entry next bar open; stop at stop price (or open if gapped through); target at target;
close-based exits at next bar open. Cost $0.46/oz per trade (spread 0.36 + slip 0.10).
1R = initial stop distance. Output: reports/trend_grid/grid.csv + trades."""
import sys, os; sys.path.insert(0, "scripts")
import numpy as np, pandas as pd
from setup_probe import load, atr, COST

K, RR, MAXHOLD_FIXED, MAXHOLD = 2.0, 3.0, 60, 2000
SWAP = 0.71

def nights_between(t0, t1):
    days = pd.date_range(t0.normalize() + pd.Timedelta(days=1), t1.normalize(), freq="D")
    return sum({1: 1, 2: 1, 3: 3, 4: 1}.get(d.day_of_week, 0) for d in days)

def signals(b, kind, n):
    c = b.close
    if kind == "don":
        up = b.high.rolling(n).max().shift(); dn = b.low.rolling(n).min().shift()
        ent = np.where(c > up, 1, np.where(c < dn, -1, 0))
        m = max(2, n // 2)
        tup = b.high.rolling(m).max().shift(); tdn = b.low.rolling(m).min().shift()
        return ent, ent, tup.values, tdn.values
    # tsmom: state signal; flip = sign change; trail = 20-bar channel
    r = c / c.shift(n) - 1
    st = np.where(r > 0, 1, np.where(r < 0, -1, 0)); st[np.isnan(r.values)] = 0
    tup = b.high.rolling(20).max().shift(); tdn = b.low.rolling(20).min().shift()
    return st, st, tup.values, tdn.values

def sim(b, kind, n, exit_, side, swap_long, ent_override=None, av=None):
    o, h, l, c = b.open.values, b.high.values, b.low.values, b.close.values
    idx = b.index; av = atr(b).values if av is None else av
    ent, flip, tup, tdn = signals(b, kind, n)
    if ent_override is not None: ent = ent_override
    out = []; i = 0; N = len(b)
    while i < N - 2:
        s = ent[i]
        if side == "long" and s < 0: s = 0
        if s == 0 or np.isnan(av[i]): i += 1; continue
        e = o[i + 1]; d = K * av[i]; stop = e - s * d; tp = e + s * RR * d
        x = None; j = i + 1
        cap = MAXHOLD_FIXED if exit_ == "fixed" else MAXHOLD
        while j < N:
            if s > 0 and l[j] <= stop: x = min(o[j], stop) if j > i + 1 else stop; break
            if s < 0 and h[j] >= stop: x = max(o[j], stop) if j > i + 1 else stop; break
            if exit_ == "fixed":
                if (s > 0 and h[j] >= tp) or (s < 0 and l[j] <= tp): x = tp; break
            elif j + 1 < N:
                if exit_ == "trail" and ((s > 0 and c[j] < tdn[j]) or (s < 0 and c[j] > tup[j])):
                    j += 1; x = o[j]; break
                if exit_ == "flip" and flip[j] == -s:
                    j += 1; x = o[j]; break
            if j - i >= cap or j == N - 1: x = c[j]; break
            j += 1
        r = s * (x - e) / d - COST / d
        sw = (swap_long if s > 0 else 0.0) * nights_between(idx[i + 1], idx[j])
        out.append((idx[i + 1], s, r - sw / d, j - i))
        i = j  # next signal can fire on the exit bar's close
    return pd.DataFrame(out, columns=["t", "side", "r", "bars"])

def stats(t):
    r = t.r.to_numpy(); n = len(r)
    if n < 10: return dict(n=n)
    y = t.groupby(t.t.dt.year).r.sum()
    eq = np.cumsum(r); ddR = (np.maximum.accumulate(np.maximum(eq, 0)) - eq).max()
    e1 = 1000 * np.cumprod(1 + 0.01 * r); dd1 = ((np.maximum.accumulate(e1) - e1) / np.maximum.accumulate(e1)).max() * 100
    return dict(n=n, R=round(r.sum(), 1), avg=round(r.mean(), 3), t=round(r.mean() / (r.std(ddof=1) / np.sqrt(n)), 2),
                win=round((r > 0).mean() * 100), yrs_pos=f"{(y > 0).sum()}/{len(y)}",
                longR=round(t.r[t.side > 0].sum(), 1), shortR=round(t.r[t.side < 0].sum(), 1),
                ddR=round(ddR, 1), ret1pct=round((e1[-1] / 1000 - 1) * 100), dd1pct=round(dd1, 1),
                **{str(k): round(v, 1) for k, v in y.items()})

if __name__ == "__main__":
    os.makedirs("reports/trend_grid", exist_ok=True)
    bars = {"H4": load("4h"), "D1": load("1D")}
    entries = [("H4", "don", 20), ("H4", "don", 55), ("D1", "don", 20), ("D1", "don", 55),
               ("D1", "ts", 63), ("D1", "ts", 252)]
    rows = []
    for tf, kind, n in entries:
        for exit_ in ("fixed", "trail", "flip"):
            for side in ("both", "long"):
                for sw in (0.0, SWAP):
                    t = sim(bars[tf], kind, n, exit_, side, sw)
                    name = f"{tf}_{kind}{n}_{exit_}_{side}_sw{sw}"
                    t.to_csv(f"reports/trend_grid/{name}.csv", index=False)
                    rows.append(dict(cfg=name, tf=tf, entry=f"{kind}{n}", exit=exit_, side=side, swap=sw, **stats(t)))
                    print(rows[-1], flush=True)
    g = pd.DataFrame(rows); g.to_csv("reports/trend_grid/grid.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\n=== swap 0.71, sorted by t ===")
    print(g[g.swap == SWAP].sort_values("t", ascending=False)[
        ["cfg", "n", "R", "avg", "t", "win", "yrs_pos", "longR", "shortR", "ddR", "ret1pct", "dd1pct"]].to_string(index=False))

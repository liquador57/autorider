"""Fast candidate-setup screen on HFM M1 2021-2026 (resampled bars), costs included, R-based.
Entry next-bar open; stop = k*ATR; target = rr*stop; stop checked before target in the same bar.
Cost per trade = (spread 0.36 + slip 0.10)/stop-distance in R. Prints R by year per candidate."""
import numpy as np, pandas as pd, itertools, sys
COST = 0.46

def load(tf):
    m = pd.read_parquet("data/history/mt5/XAUUSD_M1.parquet")
    o = m.resample(tf).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return o

def atr(b, n=14):
    pc = b.close.shift()
    tr = pd.concat([b.high - b.low, (b.high - pc).abs(), (b.low - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def sim(b, sig, a, k, rr, maxhold):
    """sig: array of +1/-1/0 at bar close; enter next open. returns DataFrame(time,r)."""
    o, h, l, c = b.open.values, b.high.values, b.low.values, b.close.values
    av = a.values; out = []; i = 0; n = len(b)
    while i < n - 2:
        s = sig[i]
        if s == 0 or np.isnan(av[i]): i += 1; continue
        e = o[i + 1]; d = k * av[i]
        stop = e - s * d; tp = e + s * rr * d; r = None
        for j in range(i + 1, min(n, i + 1 + maxhold)):
            hit_s = (l[j] <= stop) if s > 0 else (h[j] >= stop)
            hit_t = (h[j] >= tp) if s > 0 else (l[j] <= tp)
            if hit_s: r = -1.0; break
            if hit_t: r = rr; break
        if r is None:
            j = min(n - 1, i + maxhold); r = s * (c[j] - e) / d
        out.append((b.index[i + 1], r - COST / d)); i = j + 1
    return pd.DataFrame(out, columns=["t", "r"])

def report(name, t):
    if len(t) < 30: print(f"{name:<40} n={len(t)}"); return None
    y = t.groupby(t.t.dt.year).r.sum().round(0)
    pos = int((y > 0).sum())
    print(f"{name:<40} n={len(t):>5} R={t.r.sum():>7.1f} avg={t.r.mean():+.3f} yrs+={pos}/{len(y)} {y.astype(int).to_dict()}")
    return t.r.sum()

def donchian(b, n): 
    up = b.high.rolling(n).max().shift(); dn = b.low.rolling(n).min().shift()
    return np.where(b.close > up, 1, np.where(b.close < dn, -1, 0))

def ema_pull(b, d1ema, fast=20):
    e = b.close.ewm(span=fast, adjust=False).mean()
    dir_ = np.sign(b.close.resample("1D").last().ewm(span=50, adjust=False).mean().diff(5)).shift().reindex(b.index, method="ffill").fillna(0).values
    up = (b.low.shift() < e.shift()) & (b.close > e) & (dir_ > 0)
    dn = (b.high.shift() > e.shift()) & (b.close < e) & (dir_ < 0)
    return np.where(up, 1, np.where(dn, -1, 0))

def rsi(c, n=2):
    d = c.diff(); u = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean(); v = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    return 100 - 100 / (1 + u / v)

def orb(b, start_h, bars=2):
    """opening range of first `bars` bars from start hour (server time), breakout same day"""
    sig = np.zeros(len(b)); day = b.index.normalize()
    for dte, g in b.groupby(day):
        s = g[g.index.hour >= start_h]
        if len(s) <= bars + 1: continue
        hi, lo = s.high.iloc[:bars].max(), s.low.iloc[:bars].min()
        for ts, row in s.iloc[bars:bars + 6].iterrows():
            if row.close > hi: sig[b.index.get_loc(ts)] = 1; break
            if row.close < lo: sig[b.index.get_loc(ts)] = -1; break
    return sig

if __name__ == "__main__":
    for tf in ("1h", "4h"):
        b = load(tf); a = atr(b)
        for n in (20, 55):
            for k, rr in ((2, 3), (3, 4)):
                report(f"{tf} donchian{n} k{k} rr{rr}", sim(b, donchian(b, n), a, k, rr, 60))
        for k, rr in ((1.5, 2), (2, 3)):
            report(f"{tf} ema20 pullback k{k} rr{rr}", sim(b, ema_pull(b, 50), a, k, rr, 40))
        r2 = rsi(b.close, 2)
        for k, rr in ((2, 1), (3, 1)):
            sg = np.where(r2 < 5, 1, np.where(r2 > 95, -1, 0))
            report(f"{tf} rsi2 meanrev k{k} rr{rr}", sim(b, sg, a, k, rr, 12))
    b = load("1h"); a = atr(b)
    for h in (1, 8, 14, 16):
        for k, rr in ((1.5, 2),):
            report(f"1h ORB start{h}h k{k} rr{rr}", sim(b, orb(b, h), a, k, rr, 8))

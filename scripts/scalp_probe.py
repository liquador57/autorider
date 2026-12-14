"""Scalp screen on 1M/5M/15M, 2021-2026, costs in R (via setup_probe.sim). Stop floor $3 so costs stay honest."""
import sys; sys.path.insert(0, "scripts")
import numpy as np, pandas as pd
import setup_probe as sp
from setup_probe import load, atr, sim, report, donchian, rsi

def hours(b, sig, lo=9, hi=21):
    h = b.index.hour.values
    return np.where((h >= lo) & (h < hi), sig, 0)

def trend_h1(b, span=50):
    h1 = b.close.resample("1h").last().dropna().ewm(span=span, adjust=False).mean()
    d = np.sign(h1.diff(3)).shift().reindex(b.index, method="ffill").fillna(0)
    return d.values

def run(tf, fast=False):
    b = load(tf); a = atr(b).clip(lower=1.0)   # ATR floor $1 -> stop >= k*$1
    tr = trend_h1(b)
    n = {"1min": 3, "5min": 1, "15min": 1}[tf]
    mh = {"1min": 40, "5min": 24, "15min": 16}[tf]
    print(f"--- {tf}  bars={len(b)}")
    for N in (20, 50):
        for k, rr in ((2, 1.5), (3, 1)):
            report(f"{tf} donchian{N} k{k} rr{rr} 9-21h", sim(b, hours(b, donchian(b, N)), a, k, rr, mh))
    m = b.close.rolling(20).mean(); s = b.close.rolling(20).std()
    fade = np.where(b.close < m - 2 * s, 1, np.where(b.close > m + 2 * s, -1, 0))
    for k, rr in ((1.5, 1), (2, 1)):
        report(f"{tf} bollinger fade k{k} rr{rr} 9-21h", sim(b, hours(b, fade), a, k, rr, mh))
        report(f"{tf} bollinger fade WITH H1 trend k{k} rr{rr}", sim(b, hours(b, np.where(fade == tr, fade, 0)), a, k, rr, mh))
    e = b.close.ewm(span=20, adjust=False).mean()
    pu = (b.low.shift() < e.shift()) & (b.close > e) & (tr > 0)
    pd_ = (b.high.shift() > e.shift()) & (b.close < e) & (tr < 0)
    pb = np.where(pu, 1, np.where(pd_, -1, 0))
    for k, rr in ((1.5, 1.5), (2, 2)):
        report(f"{tf} ema20 pullback+H1 trend k{k} rr{rr} 9-21h", sim(b, hours(b, pb), a, k, rr, mh))
    rng = (b.high - b.low); big = rng > 2 * a.shift()
    mom = np.where(big & (b.close > b.low + 0.8 * rng), 1, np.where(big & (b.close < b.low + 0.2 * rng), -1, 0))
    for k, rr in ((1.5, 1.5), (2, 2)):
        report(f"{tf} momentum bar cont k{k} rr{rr} 9-21h", sim(b, hours(b, mom), a, k, rr, mh))
        report(f"{tf} momentum bar FADE k{k} rr{rr} 9-21h", sim(b, hours(b, -mom), a, k, rr, mh))

if __name__ == "__main__":
    for tf in sys.argv[1:] or ["5min", "15min"]:
        run(tf)

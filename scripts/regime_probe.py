"""Ex-post regime filters on the 5y SNR1.1 trade list (prior-day D1 info only). Probe, not a strategy."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_check import load_trades
from risk_sweep import curve, dd

m1 = pd.read_parquet("data/history/mt5/XAUUSD_M1.parquet")
if "time" in m1.columns: m1 = m1.set_index("time")
d1 = m1["close"].resample("1D").last().dropna()
hi = m1["high"].resample("1D").max().reindex(d1.index); lo = m1["low"].resample("1D").min().reindex(d1.index)
tr = pd.concat([hi-lo, (hi-d1.shift()).abs(), (lo-d1.shift()).abs()], axis=1).max(axis=1)
atr = tr.rolling(14).mean()
f = pd.DataFrame({"ema": d1.ewm(span=50, adjust=False).mean(), "c": d1, "atr": atr})
f["dist"] = (f.c - f.ema) / f.atr          # trend strength in ATRs
f["slope"] = f.ema.diff(10) / f.atr
f = f.shift(1)                              # use only the previous closed day
df = load_trades("reports/quant/base/trades.csv")
df["day"] = df.opened.dt.normalize()
df = df.join(f, on="day")
df["aligned"] = ((df.direction == "long") & (df.dist > 0)) | ((df.direction == "short") & (df.dist < 0))
df["year"] = df.opened.dt.year

def rep(name, g):
    r = g.r.to_numpy()
    if len(r) < 10: print(f"{name:<34} n={len(r)}"); return
    yrs = g.groupby("year").r.sum().round(0).to_dict()
    e5, e10 = curve(r, .05), curve(r, .10)
    print(f"{name:<34} n={len(r):>4} R={r.sum():>7.1f} avgR={r.mean():+.3f} 10%:{(e10[-1]/1000-1)*100:>9.0f}% dd{dd(e10):>3.0f} | {yrs}")

rep("all", df)
rep("aligned with D1 EMA50", df[df.aligned])
rep("counter-trend", df[~df.aligned])
for k in (1, 2, 3):
    rep(f"aligned & |dist|>{k} ATR", df[df.aligned & (df.dist.abs() > k)])
    rep(f"aligned & |slope|>{k/2} ATR", df[df.aligned & (df.slope.abs() > k/2)])
for slot in ("both", "zb"):
    rep(f"slot {slot} aligned", df[df.aligned & (df.slot == slot)])

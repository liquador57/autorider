"""MA1 probe: M1 XAUUSD, SMA20 vs SMA50 on median price (H+L)/2, shift 0.
Buy when SMA20 crosses above SMA50, sell when it crosses below. Signal at bar close, fill next bar open.
Exit A (stop-and-reverse): hold until the opposite cross, then flip. P&L in $/oz.
Exit B: ATR stop k*ATR14 + rr target (setup_probe.sim), R-based.
Costs: spread 0.36 + slip 0.10 = $0.46/oz per round trip."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "scripts")
from setup_probe import atr, sim, report

COST = 0.46

m = pd.read_parquet("data/history/mt5/XAUUSD_M1.parquet")
med = (m.high + m.low) / 2
f, s = med.rolling(20).mean(), med.rolling(50).mean()
above = (f > s).astype(int)
cross = above.diff().fillna(0).to_numpy()          # +1 cross up, -1 cross down
sig = np.where(cross > 0, 1, np.where(cross < 0, -1, 0))
print(f"M1 bars {len(m):,}  {m.index[0]:%Y-%m-%d}..{m.index[-1]:%Y-%m-%d}  crosses {int((sig != 0).sum()):,}")

# ---- A: stop-and-reverse
idx = np.flatnonzero(sig)
o = m.open.to_numpy()
ent = idx[:-1] + 1; ex = idx[1:] + 1
ok = ex < len(m)
ent, ex, side = ent[ok], ex[ok], sig[idx[:-1]][ok]
gross = side * (o[ex] - o[ent])
net = gross - COST
t = pd.DataFrame({"t": m.index[ent], "gross": gross, "net": net,
                  "mins": (m.index[ex] - m.index[ent]).total_seconds() / 60})
print("\nA) stop-and-reverse, $/oz (1 oz = 1 lot/100)")
print(f"trades {len(t):,}  win% {100 * (t.net > 0).mean():.1f}  avg hold {t.mins.median():.0f} min (median)")
print(f"gross ${t.gross.sum():,.0f}/oz   costs ${COST * len(t):,.0f}/oz   net ${t.net.sum():,.0f}/oz")
print(f"avg gross per trade ${t.gross.mean():+.3f} vs cost ${COST}")
y = t.groupby(t.t.dt.year)[["gross", "net"]].sum().round(0)
y["trades"] = t.groupby(t.t.dt.year).size()
print(y.to_string())
print("long net", round(t[side > 0].net.sum()), " short net", round(t[side < 0].net.sum()))

# ---- B: fixed ATR stop / target
print("\nB) ATR stop + target (R, costs in R), max hold 240 bars")
a = atr(m)
for k, rr in ((1.5, 2), (2, 2), (2, 3), (3, 3)):
    report(f"MA1 k{k} rr{rr}", sim(m, sig, a, k, rr, 240))

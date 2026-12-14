"""MA1 on Dukascopy tick data (cached hours in data/cache/ticks_raw, 2026-06-22..2026-11-15, UTC).
M1 bars built from bid ticks; SMA20 vs SMA50 on median (H+L)/2, shift 0. Signal at M1 close.
Fill = first tick of the next minute: buy at ask, sell at bid (real spread). Optional extra slip.
A) stop-and-reverse. B) k*ATR stop + rr target walked tick by tick (stop/target at bid for long, ask for short)."""
import lzma
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SLIP = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
RAW = Path("data/cache/ticks_raw")
DT = np.dtype([("ms", ">u4"), ("ask", ">u4"), ("bid", ">u4"), ("av", ">f4"), ("bv", ">f4")])

parts = []
for f in sorted(RAW.rglob("*.bi5")):
    blob = f.read_bytes()
    if not blob:
        continue
    a = np.frombuffer(lzma.decompress(blob), dtype=DT)
    t0 = pd.Timestamp(f.stem.replace("_", " ") + ":00").value
    parts.append(pd.DataFrame({"t": t0 + a["ms"].astype(np.int64) * 1_000_000,
                               "ask": a["ask"] / 1000.0, "bid": a["bid"] / 1000.0}))
tk = pd.concat(parts, ignore_index=True)
tk["t"] = pd.to_datetime(tk["t"])
tk = tk.sort_values("t").reset_index(drop=True)
print(f"ticks {len(tk):,}  {tk.t.iloc[0]}..{tk.t.iloc[-1]} UTC  price ~{tk.bid.median():.2f}  "
      f"spread median {(tk.ask - tk.bid).median():.3f}")

bars = tk.set_index("t").bid.resample("1min").ohlc().dropna()
med = (bars.high + bars.low) / 2
up = (med.rolling(20).mean() > med.rolling(50).mean()).astype(int)
cr = up.diff().fillna(0)
sig = cr[cr != 0]
sig = sig[(med.rolling(50).mean().notna()).reindex(sig.index)]
print(f"M1 bars {len(bars):,}  crosses {len(sig):,}")

T = tk.t.to_numpy(); ASK = tk.ask.to_numpy(); BID = tk.bid.to_numpy()
fill_i = np.searchsorted(T, (sig.index + pd.Timedelta(minutes=1)).to_numpy())   # first tick at/after bar close
side = np.sign(sig.to_numpy()).astype(int)


def px_in(i, s):   # entry price
    return (ASK[i] + SLIP) if s > 0 else (BID[i] - SLIP)


def px_out(i, s):  # exit price
    return (BID[i] - SLIP) if s > 0 else (ASK[i] + SLIP)


# ---- A: stop-and-reverse
rows = []
for k in range(len(side) - 1):
    i, j, s = fill_i[k], fill_i[k + 1], side[k]
    if j >= len(T):
        break
    rows.append((T[i], s, s * (px_out(j, s) - px_in(i, s)), s * (BID[j] - BID[i]), (T[j] - T[i]) / np.timedelta64(1, "m")))
A = pd.DataFrame(rows, columns=["t", "side", "net", "mid", "mins"])
A["t"] = pd.to_datetime(A.t)
print(f"\nA) stop-and-reverse (slip {SLIP}/side), $/oz")
print(f"trades {len(A):,}  win% {100 * (A.net > 0).mean():.1f}  median hold {A.mins.median():.0f} min")
print(f"no-cost P&L ${A.mid.sum():,.1f}/oz   net ${A.net.sum():,.1f}/oz   cost/trade ${(A.mid - A.net).mean():.3f}")
print(f"avg no-cost move per trade ${A.mid.mean():+.3f}")
m = A.groupby(A.t.dt.to_period("M"))[["mid", "net"]].sum().round(1)
m["trades"] = A.groupby(A.t.dt.to_period("M")).size()
print(m.to_string())
print(f"long net {A[A.side > 0].net.sum():.1f}  short net {A[A.side < 0].net.sum():.1f}")

# ---- B: ATR stop / target on ticks
pc = bars.close.shift()
atr = pd.concat([bars.high - bars.low, (bars.high - pc).abs(), (bars.low - pc).abs()], axis=1).max(axis=1).rolling(14).mean()
av = atr.reindex(sig.index).to_numpy()
print("\nB) k*ATR14 stop + rr target, walked tick by tick, max hold 240 min, one trade at a time")
for kk, rr in ((1.5, 2), (2, 3), (3, 3)):
    out, busy = [], -1
    for k in range(len(side)):
        i, s = fill_i[k], side[k]
        if i >= len(T) or i <= busy or np.isnan(av[k]):
            continue
        e = px_in(i, s); d = kk * av[k]
        stop, tp = e - s * d, e + s * rr * d
        end = np.searchsorted(T, T[i] + np.timedelta64(240, "m"))
        ex = BID[i + 1:end] if s > 0 else ASK[i + 1:end]
        hs = np.flatnonzero(ex <= stop) if s > 0 else np.flatnonzero(ex >= stop)
        ht = np.flatnonzero(ex >= tp) if s > 0 else np.flatnonzero(ex <= tp)
        a_, b_ = (hs[0] if len(hs) else 10**12), (ht[0] if len(ht) else 10**12)
        if a_ == b_ == 10**12:
            j = min(end, len(T) - 1); r = s * (px_out(j, s) - e) / d
        elif a_ < b_:
            j = i + 1 + a_; r = s * (px_out(j, s) - e) / d      # stop fill at real tick
        else:
            j = i + 1 + b_; r = rr
        out.append((T[i], r)); busy = j
    B = pd.DataFrame(out, columns=["t", "r"]); B["t"] = pd.to_datetime(B.t)
    mo = B.groupby(B.t.dt.to_period("M")).r.sum().round(0).astype(int).to_dict()
    print(f"k{kk} rr{rr}: n={len(B)} win% {100 * (B.r > 0).mean():.1f} R={B.r.sum():.1f} avg={B.r.mean():+.3f} "
          f"by month {{{', '.join(f'{str(p)}: {v}' for p, v in mo.items())}}}")

"""Null test: do trend entries beat RANDOM long entries with the same exits, stop, costs and swap?
Gold rose ~2x in 2021-2026, so any long system can look good. For each top config, replace the entry
signal with random long entries (probability tuned to give a similar trade count), 300 runs.
Reports the percentile of the real config's total R inside the random distribution."""
import sys; sys.path.insert(0, "scripts")
import numpy as np, pandas as pd
from setup_probe import load, atr
from trend_grid import sim, SWAP

bars = {"H4": load("4h"), "D1": load("1D")}
atrs = {k: atr(v).values for k, v in bars.items()}
cfgs = [("D1", "don", 55, "fixed"), ("D1", "don", 20, "fixed"), ("D1", "ts", 252, "fixed"),
        ("H4", "don", 55, "fixed"), ("H4", "don", 55, "trail"), ("H4", "don", 20, "flip"),
        ("H4", "don", 20, "fixed")]
rng = np.random.default_rng(7)
# buy-and-hold reference
for tf in ("D1",):
    b = bars[tf]; nights = len(b) * 5 / 5  # ~1 swap-night per trading day incl. Wed x3 / weekend 0
    print(f"buy&hold {b.index[0].date()}->{b.index[-1].date()}: {b.close.iloc[0]:.0f}->{b.close.iloc[-1]:.0f} "
          f"= {b.close.iloc[-1]-b.close.iloc[0]:+.0f} $/oz gross, swap ~{len(b)*SWAP:.0f} $/oz")
for tf, kind, n, ex in cfgs:
    b = bars[tf]
    real = sim(b, kind, n, ex, "long", SWAP, av=atrs[tf])
    target = len(real); p = target / len(b) * 2.0; res = []
    for _ in range(300):
        ent = (rng.random(len(b)) < p).astype(int)
        t = sim(b, kind, n, ex, "long", SWAP, ent_override=ent, av=atrs[tf])
        # rescale per-trade to the real trade count so totals are comparable
        res.append(t.r.mean() * target)
    res = np.array(res)
    pct = (res < real.r.sum()).mean() * 100
    print(f"{tf}_{kind}{n}_{ex}_long: real n={target} R={real.r.sum():+.1f} | random median {np.median(res):+.1f} "
          f"p5..p95 {np.percentile(res,5):+.1f}..{np.percentile(res,95):+.1f} | real beats {pct:.0f}% of random", flush=True)

"""Same trend grid + random-entry null test, unchanged rules, on Dukascopy H1 2010-2021
(covers the 2011-2015 gold bear). Rules/costs from trend_grid.py; data resampled to H4/D1.
Swap levels 0 / 0.35 / 0.71 $/oz/night on longs (rates were near zero then; 0.71 = stress)."""
import sys; sys.path.insert(0, "scripts")
import numpy as np, pandas as pd
from setup_probe import atr
from trend_grid import sim, stats

h1 = pd.read_parquet("data/history/dukascopy/XAUUSD_H1_2010_2021.parquet")
h1 = h1[(h1.index >= "2010-01-01") & (h1.index < "2021-03-01")]
agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
bars = {"H4": h1.resample("4h").agg(agg).dropna(), "D1": h1.resample("1D").agg(agg).dropna()}
d = bars["D1"]; print(f"data {d.index[0].date()} -> {d.index[-1].date()}  close {d.close.iloc[0]:.0f} -> {d.close.iloc[-1]:.0f}, "
                      f"peak {d.close.max():.0f} ({d.close.idxmax().date()}), low {d.close['2013':'2016'].min():.0f}")
entries = [("H4", "don", 20), ("H4", "don", 55), ("D1", "don", 20), ("D1", "don", 55), ("D1", "ts", 63), ("D1", "ts", 252)]
rows = []
for tf, kind, n in entries:
    for ex in ("fixed", "trail", "flip"):
        for side in ("both", "long"):
            for sw in (0.0, 0.35, 0.71):
                t = sim(bars[tf], kind, n, ex, side, sw)
                pf = t.r[t.r > 0].sum() / -t.r[t.r < 0].sum() if (t.r < 0).any() else np.nan
                rows.append(dict(cfg=f"{tf}_{kind}{n}_{ex}_{side}", swap=sw, PF=round(pf, 2), **stats(t)))
g = pd.DataFrame(rows); g.to_csv("reports/trend_grid/grid_2010_2021.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
yc = [c for c in g.columns if c[:2] == "20"]
for sw in (0.0, 0.35):
    s = g[g.swap == sw].sort_values("t", ascending=False)
    print(f"\n=== 2010-2021, swap {sw}: positive {(s.R > 0).sum()}/{s.R.notna().sum()} ===")
    print(s[["cfg", "n", "R", "avg", "t", "PF", "longR", "shortR", "dd1pct"] + yc].to_string(index=False))

print("\n=== leading 2021-26 configs, here (swap 0.35) ===")
lead = ["D1_don55_fixed_long", "H4_don55_fixed_long", "H4_don55_trail_long", "D1_don20_fixed_long", "D1_ts252_fixed_both"]
print(g[(g.swap == 0.35) & g.cfg.isin(lead)][["cfg", "n", "R", "t", "PF", "dd1pct"] + yc].to_string(index=False))

rng = np.random.default_rng(7); print("\nrandom-entry null (long, swap 0.35):")
for tf, kind, n, ex in [("D1", "don", 55, "fixed"), ("H4", "don", 55, "fixed"), ("H4", "don", 55, "trail"), ("D1", "don", 20, "fixed")]:
    b = bars[tf]; av = atr(b).values
    real = sim(b, kind, n, ex, "long", 0.35, av=av); N = len(real); res = []
    for _ in range(300):
        ent = (rng.random(len(b)) < N / len(b) * 2).astype(int)
        res.append(sim(b, kind, n, ex, "long", 0.35, ent_override=ent, av=av).r.mean() * N)
    res = np.array(res)
    print(f"  {tf}_{kind}{n}_{ex}_long n={N} R={real.r.sum():+.1f} | random median {np.median(res):+.1f} "
          f"p5..p95 {np.percentile(res, 5):+.1f}..{np.percentile(res, 95):+.1f} | beats {(res < real.r.sum()).mean() * 100:.0f}%", flush=True)

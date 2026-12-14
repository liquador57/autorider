import sys; sys.path.insert(0, "scripts")
import numpy as np, pandas as pd
from setup_probe import load, atr, sim, report, donchian
from risk_sweep import curve, dd
b = load("4h"); a = atr(b)
print("neighbours (k2 rr3):")
for n in (10, 15, 20, 30, 40, 55, 80):
    report(f"4h donchian{n}", sim(b, donchian(b, n), a, 2, 3, 60))
print("k/rr grid, n=20:")
for k, rr in ((1.5, 2), (1.5, 4), (2, 2), (2, 5), (2.5, 3), (3, 3)):
    report(f"4h d20 k{k} rr{rr}", sim(b, donchian(b, 20), a, k, rr, 60))
sg = donchian(b, 20)
print("long vs short:")
report("long only", sim(b, np.where(sg > 0, 1, 0), a, 2, 3, 60))
report("short only", sim(b, np.where(sg < 0, -1, 0), a, 2, 3, 60))
t = sim(b, sg, a, 2, 3, 60)
r = t.r.to_numpy()
print("\nrisk -> return / maxDD (compounded, 5.7y):")
for k in (.02, .05, .10, .15, .20):
    e = curve(r, k); print(f"  {int(k*100):>2}%  {(e[-1]/1000-1)*100:>9.0f}%  DD {dd(e):.0f}%")
rng = np.random.default_rng(1)
print("MC 5.7y reshuffled: median final / P(DD>50%)")
for k in (.02, .05, .10):
    fin, bad = [], 0
    for _ in range(3000):
        e = curve(rng.permutation(r), k); fin.append(e[-1]); bad += dd(e) > 50
    print(f"  {int(k*100):>2}%  median {np.median(fin):.0f}  P(DD>50%) {bad/3000:.2f}")
print("losing streak max:", max(len(list(g)) for v, g in __import__('itertools').groupby(r < 0) if v))

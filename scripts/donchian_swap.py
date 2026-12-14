"""H4 Donchian (n20, stop 2 ATR, TP 3R, max 60 bars) with overnight swap charged.
Swap per lot per night (100 oz): long -$71 (third-party HFM figure, 2025-26), short $0.
Unverified: MT5 symbol_info returns no swap fields. Nights = server-date rollovers held;
Wednesday->Thursday rollover counts 3x. Swap in R = nights * $/oz / stop distance."""
import sys; sys.path.insert(0, "scripts")
import numpy as np, pandas as pd
from setup_probe import load, atr, donchian, COST

def sim_swap(b, sig, a, k, rr, maxhold, swap_long, swap_short=0.0):
    o, h, l, c = b.open.values, b.high.values, b.low.values, b.close.values
    idx = b.index; av = a.values; out = []; i = 0; n = len(b)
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
        days = pd.date_range(idx[i + 1].normalize() + pd.Timedelta(days=1), idx[j].normalize(), freq="D")
        # rollover into Tue/Wed/Fri = 1 night, into Thu = 3 (weekend), into Sat/Sun/Mon = 0
        nights = sum({1: 1, 2: 1, 3: 3, 4: 1}.get(dd.day_of_week, 0) for dd in days)
        sw = (swap_long if s > 0 else swap_short) * nights
        out.append((idx[i + 1], s, r - COST / d, -sw / d, nights))
        i = j + 1
    return pd.DataFrame(out, columns=["t", "side", "r", "swap_r", "nights"])

def show(name, t):
    t = t.assign(net=t.r + t.swap_r)
    y = t.groupby(t.t.dt.year).net.sum().round(1)
    se = t.net.std() / np.sqrt(len(t))
    print(f"{name:<26} n={len(t)} net={t.net.sum():+.1f}R avg={t.net.mean():+.3f} t={t.net.mean()/se:.2f} "
          f"swap={t.swap_r.sum():+.1f}R yrs+={(y > 0).sum()}/{len(y)} {y.to_dict()}")
    for sd, nm in ((1, "long"), (-1, "short")):
        u = t[t.side == sd]
        print(f"   {nm:<6} n={len(u)} net={u.net.sum():+.1f}R avg={u.net.mean():+.3f} nights/trade={u.nights.mean():.1f}")

b = load("4h"); a = atr(b); sg = donchian(b, 20)
for sw in (0.0, 0.35, 0.71, 1.0):
    show(f"swap long ${sw:.2f}/oz/night", sim_swap(b, sg, a, 2, 3, 60, sw))
print("long only, swap $0.71:")
show("long only", sim_swap(b, np.where(sg > 0, 1, 0), a, 2, 3, 60, 0.71))

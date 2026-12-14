"""Risk-% sweep on saved R trade lists (reports/quant/base): compounding at 1-10% per trade.

  .venv\\Scripts\\python.exe scripts/risk_sweep.py
Equity is rebuilt from R (balance *= 1 + r * risk), so lot rounding / min lot are ignored.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_check import load_trades  # noqa: E402

RISKS = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10]


def curve(r, risk, start=1000.0):
    eq, out = start, []
    for x in r:
        eq = max(eq * (1 + x * risk), 0.0)
        out.append(eq)
        if eq == 0:
            out += [0.0] * (len(r) - len(out))
            break
    return np.array(out)


def dd(eq, start=1000.0):
    e = np.concatenate([[start], eq])
    return float(((np.maximum.accumulate(e) - e) / np.maximum.accumulate(e)).max() * 100)


def row(df, label):
    r = df["r"].to_numpy()
    cells = []
    for k in RISKS:
        eq = curve(r, k)
        cells.append(f"{(eq[-1] / 1000 - 1) * 100:>9.0f}% /{dd(eq):>3.0f}")
    print(f"{label:<28}{len(r):>5}{r.sum():>8.1f}R | " + " | ".join(cells))


def mc_prob_double(r, risk, n=4000, trades=300, seed=1):
    rng = np.random.default_rng(seed)
    hit = ruin = 0
    for _ in range(n):
        eq = 1000.0
        for x in rng.choice(r, trades):
            eq *= 1 + x * risk
            if eq < 500:
                ruin += 1
                break
            if eq >= 2000:
                hit += 1
                break
    return hit / n, ruin / n


def main():
    df = load_trades("reports/quant/base/trades.csv")
    df["year"] = df["opened"].dt.year
    print(f"{'set':<28}{'n':>5}{'total':>9} | " + " | ".join(f"risk {int(k*100):>2}% ret/DD" for k in RISKS))
    row(df, "ALL 2021-26 (SNR1.1)")
    for y, g in df.groupby("year"):
        row(g, f"  year {y}")
    row(df[df.opened >= "2026-01-01"], "2026 only")
    row(df[df.opened >= "2026-08-01"], "Aug-Nov 2026")
    row(df[df.slot == "zb"], "zone bounce only 5y")
    row(df[df.slot != "zb"], "SNR1 only 5y")
    print("\nMonte Carlo, 300 trades drawn from the 2026 trades (best case): P(double) / P(lose half)")
    g26 = df[df.opened >= "2026-01-01"]["r"].to_numpy()
    for k in RISKS:
        print(f"  risk {int(k*100):>2}%  {mc_prob_double(g26, k)}")
    print("Same, drawn from all 5 years:")
    for k in RISKS:
        print(f"  risk {int(k*100):>2}%  {mc_prob_double(df['r'].to_numpy(), k)}")


if __name__ == "__main__":
    main()

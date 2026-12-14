"""Median XAUUSD spread per broker-server hour from the Dukascopy parquet (ASK - BID).

  python scripts/spread_profile.py data/history/dukascopy/XAUUSD_M1.parquet --months 12 --hfm-quote 0.36

Dukascopy spreads are wider than HFM's, so by default the hourly shape is rescaled so the liquid
hours (server 9-18) match HFM's live quote, then floored at HFM's minimum. Prints the table per
year and a COST_SPREAD_BY_HOUR tuple for config.py.
"""
import argparse

import pandas as pd

LIQUID_HOURS = range(9, 19)   # server hours = London + NY, where HFM quotes ~0.34-0.36


def profile(m1: pd.DataFrame, floor: float, hfm_quote: float | None = None) -> pd.Series:
    med = m1["spread"].groupby(m1.index.hour).median().reindex(range(24))
    med = med.fillna(med.max())
    if hfm_quote:
        med = med * hfm_quote / med.loc[list(LIQUID_HOURS)].median()
    return med.clip(lower=floor).round(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--months", type=int, default=12)
    ap.add_argument("--hfm-quote", type=float, default=0.36, help="HFM spread in liquid hours; 0 = raw Dukascopy")
    ap.add_argument("--floor", type=float, default=0.34, help="HFM minimum spread (MT5 bar spread)")
    a = ap.parse_args()
    m1 = pd.read_parquet(a.path)
    by_year = pd.DataFrame({y: g["spread"].groupby(g.index.hour).median()
                            for y, g in m1.groupby(m1.index.year)}).round(2)
    print("Dukascopy median spread by server hour and year ($):")
    print(by_year.to_string())
    recent = m1[m1.index >= m1.index[-1] - pd.DateOffset(months=a.months)]
    print("Raw Dukascopy, last months:", " ".join(f"{v:.2f}" for v in profile(recent, 0)))
    table = profile(recent, a.floor, a.hfm_quote or None)
    print(f"Last {a.months} months, scaled to HFM {a.hfm_quote} (hours 9-18), floor {a.floor}:")
    print("COST_SPREAD_BY_HOUR = (" + ", ".join(f"{v:.2f}" for v in table) + ")")


if __name__ == "__main__":
    main()

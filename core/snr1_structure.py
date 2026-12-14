"""SNR1 detectors: trend + trendline, engulfing candles, support/resistance zones.

Pure functions over 5M OHLC frames. `now` = open time of the latest closed bar to use;
a swing counts only once the bar that confirms it (`confirmed_at`) is <= now.
"""
from dataclasses import dataclass

import pandas as pd

from core.structure import find_swings


@dataclass(frozen=True)
class Trendline:
    t0: pd.Timestamp
    p0: float
    t1: pd.Timestamp
    p1: float


def line_value(line: Trendline, df: pd.DataFrame, t) -> float | None:
    """Trendline price at bar t, measured in bars (like a chart line), so daily breaks and
    weekends don't bend it. None if an anchor or t is not in df."""
    i0, i1, i = df.index.get_indexer([line.t0, line.t1, pd.Timestamp(t)])
    if min(i0, i1, i) < 0 or i1 == i0:
        return None
    return line.p0 + (line.p1 - line.p0) * (i - i0) / (i1 - i0)


@dataclass(frozen=True)
class SRZone:
    top: float
    bottom: float
    touches: int


def _known_swings(m5: pd.DataFrame, now, lookback: int, n: int) -> tuple[pd.Series, pd.Series]:
    win = m5[m5.index <= pd.Timestamp(now)].iloc[-lookback:]
    if len(win) < 2 * n + 1:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    sw = find_swings(win, n)
    sw = sw[sw["confirmed_at"].notna() & (sw["confirmed_at"] <= pd.Timestamp(now))]
    return sw["swing_high"].dropna(), sw["swing_low"].dropna()


def trend_and_line(m5: pd.DataFrame, now, lookback: int = 100, n: int = 3) -> tuple[str, Trendline | None]:
    """("up", line through lowest low + latest higher low) / ("down", mirror) / ("none", None)."""
    highs, lows = _known_swings(m5, now, lookback, n)
    if len(highs) < 2 or len(lows) < 2:
        return "none", None
    up = highs.iloc[-1] > highs.iloc[-2] and lows.iloc[-1] > lows.iloc[-2]
    down = highs.iloc[-1] < highs.iloc[-2] and lows.iloc[-1] < lows.iloc[-2]
    if up == down:
        return "none", None
    pts = lows if up else highs
    a_t = pts.idxmin() if up else pts.idxmax()
    a = float(pts[a_t])
    later = pts[pts.index > a_t]
    later = later[later > a] if up else later[later < a]
    if later.empty:
        return "none", None
    return ("up" if up else "down"), Trendline(a_t, a, later.index[-1], float(later.iloc[-1]))


def is_bearish_engulfing(prev: pd.Series, cur: pd.Series) -> bool:
    return bool(prev["close"] > prev["open"] and cur["close"] < cur["open"]
                and cur["open"] >= prev["close"] and cur["close"] <= prev["open"])


def is_bullish_engulfing(prev: pd.Series, cur: pd.Series) -> bool:
    return bool(prev["close"] < prev["open"] and cur["close"] > cur["open"]
                and cur["open"] <= prev["close"] and cur["close"] >= prev["open"])


def sr_zones(m5: pd.DataFrame, now, lookback: int = 100, n: int = 3, width: float = 8.0,
             min_touches: int = 2) -> list[SRZone]:
    """Swing highs + lows clustered (greedy, sorted by price) into bands no taller than `width`."""
    highs, lows = _known_swings(m5, now, lookback, n)
    prices = sorted([float(v) for v in highs] + [float(v) for v in lows])
    zones, cluster = [], []
    for p in prices + [None]:
        if p is not None and (not cluster or p - cluster[0] <= width):
            cluster.append(p)
            continue
        if len(cluster) >= min_touches:
            zones.append(SRZone(top=cluster[-1], bottom=cluster[0], touches=len(cluster)))
        cluster = [p] if p is not None else []
    return zones

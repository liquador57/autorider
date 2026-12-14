"""Market-structure detectors. Pure functions over OHLC frames (closed bars only)."""
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from core.levels import Levels

Direction = Literal["long", "short"]
SWEEP_TF = pd.Timedelta("15min")


@dataclass(frozen=True)
class Sweep:
    time: pd.Timestamp      # close time of the 15M sweep candle
    direction: Direction
    level: float            # PDL (long) or PDH (short)
    extreme: float          # wick extreme beyond the level
    bar_range: float


@dataclass(frozen=True)
class BOS:
    time: pd.Timestamp
    broken_level: float
    extreme: float


@dataclass(frozen=True)
class Zone:
    top: float
    bottom: float
    time: pd.Timestamp


# ---------------------------------------------------------------- swings
def find_swings(df: pd.DataFrame, n: int = 2) -> pd.DataFrame:
    """Fractal swings: strictly higher high / lower low than n bars each side.
    `confirmed_at` = index of bar i+n (the earliest moment the swing is known)."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    size = len(df)
    sh = np.full(size, np.nan)
    sl = np.full(size, np.nan)
    conf = [pd.NaT] * size
    for i in range(n, size - n):
        nb_h = np.r_[h[i - n:i], h[i + 1:i + n + 1]]
        nb_l = np.r_[l[i - n:i], l[i + 1:i + n + 1]]
        if h[i] > nb_h.max():
            sh[i] = h[i]
        if l[i] < nb_l.min():
            sl[i] = l[i]
        if not (np.isnan(sh[i]) and np.isnan(sl[i])):
            conf[i] = df.index[i + n]
    return pd.DataFrame({"swing_high": sh, "swing_low": sl, "confirmed_at": conf}, index=df.index)


# ---------------------------------------------------------------- sweep
def detect_sweep(bar: pd.Series, t, levels: Levels, direction: Direction) -> Sweep | None:
    """Wick beyond PDL/PDH, close back inside. `t` = the candle's close time."""
    rng = float(bar["high"] - bar["low"])
    if direction == "long" and bar["low"] < levels.pdl and bar["close"] > levels.pdl:
        return Sweep(pd.Timestamp(t), "long", levels.pdl, float(bar["low"]), rng)
    if direction == "short" and bar["high"] > levels.pdh and bar["close"] < levels.pdh:
        return Sweep(pd.Timestamp(t), "short", levels.pdh, float(bar["high"]), rng)
    return None


# ---------------------------------------------------------------- BOS
def _bar_len(df: pd.DataFrame) -> pd.Timedelta:
    return pd.Series(df.index).diff().median() if len(df) > 1 else pd.Timedelta("5min")


def detect_bos(entry_df: pd.DataFrame, sweep: Sweep, direction: Direction,
               max_bars: int = 20, n: int = 2) -> BOS | None:
    tf = _bar_len(entry_df)
    swings = find_swings(entry_df, n)
    col = "swing_high" if direction == "long" else "swing_low"
    swings = swings[swings[col].notna() & (swings.index >= sweep.time - max_bars * tf)]
    candidates = entry_df[entry_df.index >= sweep.time].iloc[:max_bars]
    for ct, bar in candidates.iterrows():
        known = swings[(swings.index < ct) & (swings["confirmed_at"] <= ct)]
        if known.empty:
            continue
        level = float(known[col].iloc[-1])
        if direction == "long" and bar["close"] > level:
            return BOS(ct, level, float(bar["high"]))
        if direction == "short" and bar["close"] < level:
            return BOS(ct, level, float(bar["low"]))
    return None


# ---------------------------------------------------------------- order block
def find_order_block(entry_df: pd.DataFrame, sweep: Sweep, bos: BOS, direction: Direction) -> Zone | None:
    seg = entry_df[(entry_df.index >= sweep.time - SWEEP_TF) & (entry_df.index < bos.time)]
    opp = seg[seg["close"] < seg["open"]] if direction == "long" else seg[seg["close"] > seg["open"]]
    if opp.empty:
        return None
    row = opp.iloc[-1]
    return Zone(float(row["high"]), float(row["low"]), opp.index[-1])


def equilibrium(sweep_extreme: float, bos_extreme: float) -> float:
    return (sweep_extreme + bos_extreme) / 2.0


# ---------------------------------------------------------------- FVG / iFVG
def _gaps(df: pd.DataFrame, bullish: bool) -> list[Zone]:
    h, l, idx = df["high"].to_numpy(), df["low"].to_numpy(), df.index
    out = []
    for i in range(2, len(df)):
        if bullish and h[i - 2] < l[i]:
            out.append(Zone(float(l[i]), float(h[i - 2]), idx[i - 1]))
        if not bullish and l[i - 2] > h[i]:
            out.append(Zone(float(l[i - 2]), float(h[i]), idx[i - 1]))
    return out


def find_fvgs(df: pd.DataFrame, direction: Direction) -> list[Zone]:
    return _gaps(df, bullish=(direction == "long"))


def find_ifvgs(df: pd.DataFrame, direction: Direction, lookback: int = 30) -> list[Zone]:
    """Opposite-direction gaps that a later candle has closed fully through."""
    recent = df.iloc[-lookback:]
    out = []
    for g in _gaps(recent, bullish=(direction != "long")):
        after = recent[recent.index > g.time + (recent.index[1] - recent.index[0])]
        if direction == "long" and (after["close"] > g.top).any():
            out.append(g)
        if direction == "short" and (after["close"] < g.bottom).any():
            out.append(g)
    return out


def ob_qualifies(ob: Zone, eq: float, gaps: list[Zone], direction: Direction) -> bool:
    in_discount = ob.top <= eq if direction == "long" else ob.bottom >= eq
    overlaps = any(ob.bottom <= g.top and g.bottom <= ob.top for g in gaps)
    return in_discount or overlaps


# ---------------------------------------------------------------- liquidity pools
def liquidity_pools(m15: pd.DataFrame, from_price: float, direction: Direction,
                    levels: Levels, tol: float = 0.30, n: int = 2) -> list[float]:
    """Nearest-first target prices beyond from_price: unbroken swings, equal
    highs/lows (clustered within tol, extreme kept), then opposite PDH/PDL."""
    sw = find_swings(m15, n)
    long = direction == "long"
    col, price_col = ("swing_high", "high") if long else ("swing_low", "low")
    cands = []
    for t, v in sw[col].dropna().items():
        later = m15.loc[m15.index > t, price_col]
        broken = (later > v).any() if long else (later < v).any()
        beyond = v > from_price if long else v < from_price
        if beyond and not broken:
            cands.append(float(v))
    opposite = levels.pdh if long else levels.pdl
    if (opposite > from_price) if long else (opposite < from_price):
        cands.append(float(opposite))
    cands.sort(reverse=not long)
    pools: list[float] = []
    for v in cands:
        if pools and abs(v - pools[-1]) <= tol:
            pools[-1] = max(pools[-1], v) if long else min(pools[-1], v)
        else:
            pools.append(v)
    return pools

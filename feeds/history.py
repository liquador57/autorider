"""Offline multi-year history (Dukascopy) for backtests: no MT5 needed.

Frames match feeds/mt5_data.py: naive DatetimeIndex in broker server time
(NY+7, core/clock.py), columns open high low close spread (bid prices, spread in $).
"""
import lzma
import struct
from pathlib import Path

import numpy as np
import pandas as pd

from core.clock import SERVER_MINUS_NY

SCALE = {"XAUUSD": 1000.0}          # Dukascopy integer price scale
REC = struct.Struct(">5if")         # seconds, open, close, low, high, volume


def decode_bi5(blob: bytes, day: pd.Timestamp, scale: float) -> pd.DataFrame:
    """One Dukascopy daily candle file -> UTC-indexed OHLCV frame."""
    if not blob:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    raw = lzma.decompress(blob)
    a = np.frombuffer(raw, dtype=np.dtype([("t", ">i4"), ("o", ">i4"), ("c", ">i4"), ("l", ">i4"),
                                           ("h", ">i4"), ("v", ">f4")]))
    idx = day + pd.to_timedelta(a["t"].astype(np.int64), unit="s")
    return pd.DataFrame({"open": a["o"] / scale, "high": a["h"] / scale, "low": a["l"] / scale,
                         "close": a["c"] / scale, "volume": a["v"].astype(float)}, index=idx)


def utc_to_server(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    ny = pd.DatetimeIndex(idx).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
    return ny + SERVER_MINUS_NY


def decode_day(bid_path: Path, scale: float, keep_volume: bool = False) -> pd.DataFrame:
    """One cached BID file (+ its ASK twin) -> UTC-indexed bid OHLC + spread (+ volume)."""
    day = pd.Timestamp(bid_path.name.split("_")[0])
    ask_path = bid_path.with_name(bid_path.name.replace("_BID", "_ASK"))
    bid = decode_bi5(bid_path.read_bytes(), day, scale)
    if bid.empty:
        return bid
    ask = decode_bi5(ask_path.read_bytes(), day, scale) if ask_path.exists() else bid.iloc[0:0]
    bid = bid[bid["volume"] > 0]                      # closed-market filler bars have no volume
    spread = (ask["open"].reindex(bid.index) - bid["open"]).clip(lower=0)
    bid = bid.assign(spread=spread.fillna(spread.median() if spread.notna().any() else 0.0))
    cols = ["open", "high", "low", "close", "spread"] + (["volume"] if keep_volume else [])
    return bid[cols]


def build_parquet(raw_dir: Path, out: Path, symbol: str = "XAUUSD", keep_volume: bool = False) -> pd.DataFrame:
    """Merge cached BID/ASK daily files into one server-time M1 parquet."""
    scale = SCALE.get(symbol, 1000.0)
    parts = [p for p in (decode_day(b, scale, keep_volume) for b in sorted(Path(raw_dir).rglob("*_BID.bi5")))
             if not p.empty]
    df = pd.concat(parts).sort_index()
    df.index = utc_to_server(df.index)
    df = df[~df.index.duplicated(keep="first")].astype(float)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    return df


def load_history_m1(path: Path, start=None, end=None) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if start is not None or end is not None:
        df = df.loc[start:end]
    return df


def d1_from_m1(m1: pd.DataFrame) -> pd.DataFrame:
    """Daily bars on the broker day (server midnight = NY 17:00), like MT5 D1."""
    from feeds.mt5_data import resample
    return resample(m1, "1D")

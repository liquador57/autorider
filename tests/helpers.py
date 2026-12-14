"""Test-only candle builders."""
import pandas as pd

# backtest cost settings switched off, for tests that check exact prices / R
NO_COSTS = dict(COST_SPREAD_BY_HOUR=(), COST_SLIPPAGE=0.0, COST_SWAP_LONG=0.0, COST_SWAP_SHORT=0.0)


def bars(rows, start, freq, spread=0.3):
    """rows: list of (open, high, low, close). Returns OHLC+spread frame, naive index."""
    idx = pd.date_range(start=start, periods=len(rows), freq=freq)
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx, dtype=float)
    df["spread"] = float(spread)
    return df


def flat(price, n, start, freq, width=0.2):
    """n quiet candles around price."""
    return bars([(price, price + width, price - width, price)] * n, start, freq)

"""Normal vs fast market, judged on the 15M sweep candle."""
import pandas as pd

M15 = pd.Timedelta("15min")


def avg_range(m15: pd.DataFrame, sweep_time, lookback: int = 96) -> float | None:
    """Mean high-low of the `lookback` 15M candles before the sweep candle; None if not enough."""
    bar_open = pd.Timestamp(sweep_time) - M15
    prior = m15[m15.index < bar_open].iloc[-lookback:]
    if len(prior) < lookback:
        return None
    return float((prior["high"] - prior["low"]).mean())


def is_fast(m15: pd.DataFrame, sweep_time, mult: float = 1.5, lookback: int = 96) -> bool:
    """sweep_time = close time of the sweep candle. Fast if its range >= mult x
    the mean range of the `lookback` candles before it."""
    bar_open = pd.Timestamp(sweep_time) - M15
    if bar_open not in m15.index:
        return False
    prior = m15[m15.index < bar_open].iloc[-lookback:]
    if len(prior) < lookback:
        return False
    sweep_range = m15.loc[bar_open, "high"] - m15.loc[bar_open, "low"]
    avg = (prior["high"] - prior["low"]).mean()
    return bool(sweep_range >= mult * avg - 1e-9)


def entry_tf(fast: bool) -> str:
    return "1min" if fast else "5min"

import pandas as pd

from core.snr1_structure import (SRZone, Trendline, is_bearish_engulfing, is_bullish_engulfing, line_value, sr_zones,
                                 trend_and_line)
from tests.helpers import bars

T = pd.Timestamp


def zigzag(pivots, start="2026-07-17 00:00", leg=4, width=0.2):
    """5M bars whose closes walk linearly between pivot prices (leg bars per leg)."""
    closes = [pivots[0]]
    for a, b in zip(pivots, pivots[1:]):
        closes += [a + (b - a) * k / leg for k in range(1, leg + 1)]
    return bars([(c, c + width, c - width, c) for c in closes], start, "5min")


UP = [106, 100, 110, 104, 114, 108, 118, 112]      # lows 100,104,108 ; highs 110,114,118
DOWN = [112, 118, 108, 114, 104, 110, 100, 106]    # highs 118,114,110 ; lows 108,104,100


def test_uptrend_line_through_lowest_low_and_latest_hl():
    df = zigzag(UP)
    trend, line = trend_and_line(df, df.index[-1], lookback=100, n=3)
    assert trend == "up"
    assert line.p0 == 100 - 0.2 and line.p1 == 108 - 0.2
    assert line.t0 < line.t1


def test_downtrend_mirror():
    df = zigzag(DOWN)
    trend, line = trend_and_line(df, df.index[-1], lookback=100, n=3)
    assert trend == "down"
    assert line.p0 == 118 + 0.2 and line.p1 == 110 + 0.2


def test_mixed_swings_is_none():
    df = zigzag([106, 100, 118, 104, 110, 98, 114, 108])   # highs fall then rise, lows mixed
    assert trend_and_line(df, df.index[-1], lookback=100, n=3) == ("none", None)


def test_unconfirmed_swing_ignored():
    df = zigzag(UP)
    hl_time = df["low"].iloc[-10:].idxmin()               # the 108 low, confirmed 3 bars later
    trend, line = trend_and_line(df, hl_time + pd.Timedelta("10min"), lookback=100, n=3)
    assert line is None or line.p1 != 108 - 0.2


def test_line_value_extrapolates():
    df = bars([(1, 1, 1, 1)] * 30, "2026-07-17 00:00", "5min")
    t0, t1 = df.index[0], df.index[12]
    line = Trendline(t0, 100.0, t1, 108.0)
    assert line_value(line, df, df.index[24]) == 116.0
    assert line_value(line, df, t0) == 100.0
    assert line_value(line, df.iloc[5:], df.index[24]) is None     # anchor no longer in the frame


def _c(o, c):
    return pd.Series({"open": o, "high": max(o, c) + 0.1, "low": min(o, c) - 0.1, "close": c})


def test_bearish_engulfing_body_covers_body():
    assert is_bearish_engulfing(_c(100, 102), _c(102.5, 99.5))
    assert is_bearish_engulfing(_c(100, 102), _c(102, 100))          # equal edges count
    assert not is_bearish_engulfing(_c(100, 102), _c(101.5, 99.5))  # open below prev close


def test_doji_prev_not_engulfing():
    assert not is_bearish_engulfing(_c(100, 100), _c(101, 99))
    assert not is_bullish_engulfing(_c(100, 100), _c(99, 101))


def test_bullish_engulfing_mirror():
    assert is_bullish_engulfing(_c(102, 100), _c(99.5, 102.5))
    assert not is_bullish_engulfing(_c(100, 102), _c(99.5, 102.5))  # prev not red


def test_zones_cluster_within_width():
    # swing lows at 3850, 3854, 3857 and a lone swing high far away
    df = zigzag([3862, 3850, 3866, 3854, 3870, 3857, 3880, 3866])
    zones = sr_zones(df, df.index[-1], lookback=100, n=3, width=8.0, min_touches=2)
    assert SRZone(top=3857 - 0.2, bottom=3850 - 0.2, touches=3) in zones
    assert all(z.touches >= 2 for z in zones)
    assert not any(z.bottom <= 3880 <= z.top + 0.5 for z in zones)


def test_line_is_measured_in_bars_not_clock_time():
    # 1-hour daily break between bar 3 and bar 4: the line must move 1 bar's worth, not 13
    idx = list(pd.date_range("2026-07-17 22:40", periods=4, freq="5min")) + \
          list(pd.date_range("2026-07-18 00:00", periods=3, freq="5min"))
    df = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}, index=pd.DatetimeIndex(idx))
    line = Trendline(df.index[0], 100.0, df.index[2], 102.0)      # +$1 per bar
    assert line_value(line, df, df.index[3]) == 103.0
    assert line_value(line, df, df.index[4]) == 104.0             # first bar after the gap

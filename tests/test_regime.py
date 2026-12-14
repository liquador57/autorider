import pandas as pd
from core.regime import is_fast, entry_tf
from tests.helpers import bars

T = pd.Timestamp


def _m15(sweep_range, history=96, base_range=2.0):
    rows = [(2400, 2400 + base_range, 2400, 2401)] * history + [(2400, 2400 + sweep_range, 2400, 2401)]
    return bars(rows, "2026-07-16 00:00", "15min")


def _sweep_time(df):
    return df.index[-1] + pd.Timedelta("15min")   # close time of the last (sweep) bar


def test_fast_when_range_at_1_5x():
    df = _m15(3.0)
    assert is_fast(df, _sweep_time(df)) is True


def test_normal_below():
    df = _m15(2.9)
    assert is_fast(df, _sweep_time(df)) is False


def test_insufficient_history_is_normal():
    df = _m15(10.0, history=50)
    assert is_fast(df, _sweep_time(df)) is False


def test_entry_tf():
    assert entry_tf(True) == "1min" and entry_tf(False) == "5min"


def test_avg_range_of_prior_96():
    from core.regime import avg_range
    df = _m15(5.0, base_range=2.0)
    assert avg_range(df, _sweep_time(df)) == 2.0


def test_avg_range_none_without_history():
    from core.regime import avg_range
    df = _m15(5.0, history=50)
    assert avg_range(df, _sweep_time(df)) is None

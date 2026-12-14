import pandas as pd
from feeds.mt5_data import resample
from tests.helpers import bars


def test_resample_5min_ohlc():
    m1 = bars([(1, 2, 0.5, 1.5), (1.5, 3, 1, 2), (2, 2.5, 0.2, 1), (1, 1.1, 0.9, 1), (1, 4, 1, 3.5)],
              "2026-07-17 12:00", "1min")
    m1["spread"] = [0.3, 0.3, 0.9, 0.3, 0.3]
    r = resample(m1, "5min")
    assert len(r) == 1
    row = r.iloc[0]
    assert (row.open, row.high, row.low, row.close) == (1, 4, 0.2, 3.5)
    assert row.spread == 0.9
    assert r.index[0] == pd.Timestamp("2026-07-17 12:00")


def test_resample_skips_empty_gaps():
    a = bars([(1, 2, 0, 1)] * 5, "2026-07-17 23:55", "1min")     # Friday
    b = bars([(1, 2, 0, 1)] * 5, "2026-07-20 00:00", "1min")     # Monday
    r = resample(pd.concat([a, b]), "5min")
    assert len(r) == 2 and not r.isna().any().any()

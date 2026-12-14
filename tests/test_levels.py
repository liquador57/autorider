import pandas as pd
from core.levels import previous_day_levels, Levels
from tests.helpers import bars

# Thu 2026-07-16, Fri 07-17, Mon 07-20 daily bars (server-time midnight opens)
D1 = bars([(2400, 2410, 2390, 2405), (2405, 2420, 2395, 2415), (2415, 2425, 2400, 2410)],
          "2026-07-16", "D")
D1.index = pd.DatetimeIndex([pd.Timestamp("2026-07-16"), pd.Timestamp("2026-07-17"), pd.Timestamp("2026-07-20")])


def test_previous_day_levels_normal():
    lv = previous_day_levels(D1, pd.Timestamp("2026-07-17 12:00"))
    assert lv == Levels(pdh=2410.0, pdl=2390.0, day=pd.Timestamp("2026-07-16").date())


def test_monday_uses_friday():
    lv = previous_day_levels(D1, pd.Timestamp("2026-07-20 09:00"))
    assert lv.day == pd.Timestamp("2026-07-17").date()
    assert (lv.pdh, lv.pdl) == (2420.0, 2395.0)


def test_no_previous_bar_returns_none():
    assert previous_day_levels(D1, pd.Timestamp("2026-07-16 10:00")) is None

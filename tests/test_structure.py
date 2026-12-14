import math
import pandas as pd
from core.levels import Levels
from core.structure import (
    find_swings, detect_sweep, Sweep, detect_bos, find_order_block, Zone,
    equilibrium, find_fvgs, find_ifvgs, ob_qualifies, liquidity_pools,
)
from tests.helpers import bars

T = pd.Timestamp
LV = Levels(pdh=2420.0, pdl=2400.0, day=T("2026-07-16").date())


# ---------- swings ----------
def test_swing_not_known_before_confirmation():
    df = bars([(10, 11, 9, 10)] * 5 + [(10, 15, 9, 10)] + [(10, 11, 9, 10)] * 4, "2026-07-17 12:00", "5min")
    sw = find_swings(df, n=2)
    i = df.index[5]
    assert sw.loc[i, "swing_high"] == 15
    assert sw.loc[i, "confirmed_at"] == df.index[7]
    assert math.isnan(sw.loc[df.index[4], "swing_high"])


# ---------- sweep ----------
def _bar(o, h, l, c):
    return pd.Series({"open": o, "high": h, "low": l, "close": c, "spread": 0.3})


def test_sweep_long_wick_below_close_above():
    sw = detect_sweep(_bar(2402, 2403, 2398, 2401), T("2026-07-17 12:15"), LV, "long")
    assert sw == Sweep(time=T("2026-07-17 12:15"), direction="long", level=2400.0, extreme=2398.0, bar_range=5.0)


def test_no_sweep_when_close_below_pdl():
    assert detect_sweep(_bar(2402, 2403, 2398, 2399), T("2026-07-17 12:15"), LV, "long") is None


def test_outside_bar_only_bias_side():
    b = _bar(2410, 2422, 2398, 2410)
    assert detect_sweep(b, T("2026-07-17 12:15"), LV, "long").level == 2400.0
    assert detect_sweep(b, T("2026-07-17 12:15"), LV, "short").level == 2420.0


# ---------- BOS / OB ----------
def _long_sequence():
    """5M bars: swing high at 2406 before sweep; sweep low 2398; bearish OB; BOS close 2407."""
    rows = [
        (2403, 2404, 2402, 2403),  # 11:30
        (2403, 2404, 2402, 2403),  # 11:35
        (2403, 2406, 2402, 2404),  # 11:40 swing high 2406
        (2404, 2405, 2401, 2402),  # 11:45
        (2402, 2403, 2400, 2401),  # 11:50
        (2401, 2402, 2398, 2400),  # 11:55 sweep low (inside the 15M sweep bar 11:45-12:00)
        (2400, 2402, 2399, 2401),  # 12:00
        (2401, 2402, 2399.5, 2400),  # 12:05 bearish -> order block
        (2400, 2405, 2400, 2404.5),  # 12:10
        (2404.5, 2408, 2404, 2407),  # 12:15 close 2407 > 2406 -> BOS
    ]
    return bars(rows, "2026-07-17 11:30", "5min")


SWEEP = Sweep(time=T("2026-07-17 12:00"), direction="long", level=2400.0, extreme=2398.0, bar_range=5.0)


def test_bos_long_requires_close_not_wick():
    df = _long_sequence()
    df.loc[df.index[-1], "close"] = 2405.5  # wick above 2406 but close below
    assert detect_bos(df, SWEEP, "long") is None


def test_bos_long_detected():
    bos = detect_bos(_long_sequence(), SWEEP, "long")
    assert bos.time == T("2026-07-17 12:15")
    assert bos.broken_level == 2406
    assert bos.extreme == 2408


def test_bos_expires_after_20_bars():
    df = _long_sequence()
    quiet = bars([(2401, 2402, 2400.5, 2401)] * 21, "2026-07-17 12:00", "5min")
    late_break = bars([(2401, 2408, 2401, 2407)], "2026-07-17 13:45", "5min")
    df = pd.concat([df.iloc[:6], quiet, late_break])
    assert detect_bos(df, SWEEP, "long", max_bars=20) is None


def test_order_block_is_last_bearish_before_impulse():
    df = _long_sequence()
    bos = detect_bos(df, SWEEP, "long")
    ob = find_order_block(df, SWEEP, bos, "long")
    assert ob == Zone(top=2402.0, bottom=2399.5, time=T("2026-07-17 12:05"))


def test_equilibrium_midpoint():
    assert equilibrium(2000, 2010) == 2005


# ---------- FVG ----------
def test_fvg_long_detected():
    df = bars([(2000, 2001, 1999, 2000.5), (2000.5, 2004, 2000.5, 2003.5), (2003.5, 2005, 2003, 2004)],
              "2026-07-17 12:00", "5min")
    assert find_fvgs(df, "long") == [Zone(top=2003.0, bottom=2001.0, time=T("2026-07-17 12:05"))]


def test_ifvg_long_from_closed_through_bearish_gap():
    rows = [(2010, 2011, 2008, 2008.5), (2008.5, 2008.5, 2005, 2005.5), (2005.5, 2006, 2004, 2004.5),
            (2004.5, 2012, 2004.5, 2011.5)]  # bearish gap 2006..2008 then closed above 2008
    df = bars(rows, "2026-07-17 12:00", "5min")
    assert find_ifvgs(df, "long") == [Zone(top=2008.0, bottom=2006.0, time=T("2026-07-17 12:05"))]


def test_ob_qualifies_discount_or_gap():
    ob = Zone(top=2402.0, bottom=2399.5, time=T("2026-07-17 12:05"))
    assert ob_qualifies(ob, eq=2403.0, gaps=[], direction="long") is True       # in discount
    assert ob_qualifies(ob, eq=2401.0, gaps=[], direction="long") is False
    gap = Zone(top=2401.5, bottom=2401.0, time=T("2026-07-17 12:10"))
    assert ob_qualifies(ob, eq=2401.0, gaps=[gap], direction="long") is True    # overlaps gap


# ---------- pools ----------
def test_pools_nearest_first_with_equal_highs():
    rows = [(2005, 2006, 2004, 2005)] * 2 + [(2005, 2012.10, 2004, 2005)] + [(2005, 2006, 2004, 2005)] * 3 \
        + [(2005, 2012.30, 2004, 2005)] + [(2005, 2006, 2004, 2005)] * 2
    m15 = bars(rows, "2026-07-17 06:00", "15min")
    lv = Levels(pdh=2020.0, pdl=1990.0, day=T("2026-07-16").date())
    assert liquidity_pools(m15, from_price=2007.0, direction="long", levels=lv) == [2012.30, 2020.0]

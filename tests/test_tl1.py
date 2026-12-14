from dataclasses import replace

import pandas as pd

from config import load
from core.risk import SymbolSpec, size_lots
from core.setup import PlaceLimit
from core.tl1 import TL1Machine
from tests.helpers import bars
from tests.test_snr1 import mirror
from tests.test_snr1_structure import zigzag

S = load(STRATEGY="tl1")
SPEC = SymbolSpec(100, 0.01, 1.0, 0.01, 0.01, 50, 2)
FIVE = pd.Timedelta("5min")

# uptrend: lows 3836, 3842, 3852 (line $1/bar: 3860.8 at bar 29), highs 3876, 3878, 3880 (resistance zone)
BASE = zigzag([3846, 3836, 3876, 3842, 3878, 3852, 3880, 3866], start="2026-07-17 00:00")
TOUCH = [(3864, 3864.2, 3862.0, 3863.0)]                 # red, low within $1.50 of line, closes above
ENGULF = [(3862.9, 3865.5, 3862.4, 3864.5)]              # bullish engulfing, closes above line
BREAK = [(3863, 3863.2, 3859.0, 3860.0)]                 # closes below the line (3861.8 at bar 30)
DRIFT = [(p, p + 0.2, p - 0.2, p) for p in (3869 + 1.5 * k for k in range(6))]   # rises clear of line


def frame(*extra_rows):
    rows = [r for group in extra_rows for r in group]
    return pd.concat([BASE, bars(rows, BASE.index[-1] + FIVE, "5min")])


def run(df, s=S, start_bar=20, busy=False):
    m, acts = TL1Machine(s), []
    for i in range(start_bar, len(df)):
        t = df.index[i] + FIVE
        if not m.wants_bar(t, busy):
            continue
        frames = {"5min": df.iloc[: i + 1], "1min": df.iloc[:0], "15min": df.iloc[:0]}
        acts += m.on_bar(t, frames, 1000.0, SPEC, 0.3, [0.3] * 60)
    return m, acts


def orders(acts):
    return [a for a in acts if isinstance(a, PlaceLimit)]


def logged(acts, text):
    return any(text in getattr(a, "msg", "") for a in acts)


def test_bounce_off_rising_line_goes_long():
    m, acts = run(frame(TOUCH, ENGULF))
    (o,) = orders(acts)
    p = o.plan
    assert p.direction == "long" and p.market is True
    assert p.entry == 3864.5
    assert p.stop == 3862.0 - 1.0                        # pullback low - buffer
    assert p.tp1 == 3876 + 0.2                           # bottom of resistance zone (swing high)
    assert p.lots == size_lots(1000.0, 3864.5, 3861.0, SPEC, 0.03)
    assert m.state.value == "placed"


def test_mirror_downtrend_goes_short():
    m, acts = run(mirror(frame(TOUCH, ENGULF)))
    (o,) = orders(acts)
    assert o.plan.direction == "short"
    assert abs(o.plan.entry - (7700 - 3864.5)) < 1e-9
    assert abs(o.plan.stop - (7700 - 3861.0)) < 1e-9


def test_close_through_line_cancels():
    m, acts = run(frame(TOUCH, BREAK, ENGULF))
    assert orders(acts) == []
    assert logged(acts, "line_broken")


def test_no_engulfing_in_window_cancels():
    m, acts = run(frame(TOUCH, DRIFT))
    assert orders(acts) == []
    assert logged(acts, "no_signal")


def test_no_touch_no_trade():
    m, acts = run(frame(DRIFT))
    assert orders(acts) == [] and not logged(acts, "touch")


def test_no_zone_uses_fixed_2r_target():
    m, acts = run(frame(TOUCH, ENGULF), s=replace(S, TL1_ZONE_WIDTH=0.5, TL1_NO_ZONE_RR=2.0))
    (o,) = orders(acts)
    assert abs(o.plan.tp1 - (3864.5 + 2 * 3.5)) < 1e-9 and o.plan.tp2 is None


def test_no_zone_skips_when_fallback_off():
    m, acts = run(frame(TOUCH, ENGULF), s=replace(S, TL1_ZONE_WIDTH=0.5))
    assert orders(acts) == [] and [k.reason for k in m.skips] == ["no_zone"]


def test_rr_below_min_skips():
    m, acts = run(frame(TOUCH, ENGULF), s=replace(S, TL1_MIN_RR=10))
    assert orders(acts) == [] and [k.reason for k in m.skips] == ["rr_below_min"]


def test_busy_blocks_and_lifecycle():
    m, acts = run(frame(TOUCH, ENGULF), busy=True)
    assert orders(acts) == []
    m, _ = run(frame(TOUCH, ENGULF))
    m.notify_filled()
    assert m.state.value == "in_trade" and not m.wants_bar(pd.Timestamp("2026-07-17 05:00"), False)
    m.notify_closed()
    assert m.state.value == "watch"


def test_tl1_config_overrides():
    s = load(STRATEGY="tl1")
    assert s.RISK_PCT == 0.03 and abs(s.TP1_CLOSE_FRACTION - 1 / 3) < 1e-12
    assert s.MAX_OPEN_TRADES == 1 and s.MAX_LOSSES_PER_DAY >= 10_000


# ------------------------------------------------------------------ limit-at-line mode (2026-11-23)
from core.setup import CancelOrder  # noqa: E402
from core.tl1 import atr14, in_hours, line_now  # noqa: E402
from core.trade import TradeState  # noqa: E402

LIM = load(STRATEGY="tl1", TL1_ENTRY="limit", TL1_LOOKBACK=60)


def step(m, df, busy=False):
    t = df.index[-1] + FIVE
    assert m.wants_bar(t, busy)
    return m.on_bar(t, {"5min": df}, 1000.0, SPEC, 0.3, [])


def test_limit_order_sits_on_the_line():
    df = frame(DRIFT[:1])
    m = TL1Machine(LIM)
    (o,) = [a for a in step(m, df) if isinstance(a, PlaceLimit)]
    trend, _, lv, lv_next = line_now(df, 60, 3)
    p = o.plan
    dist = max(0.25 * atr14(df), 3.0)
    assert trend == "up" and p.direction == "long" and not p.market
    assert p.entry == round(lv_next, 2) and abs(p.entry - p.stop - dist) < 1e-9
    assert abs(p.tp1 - (p.entry + 2 * dist)) < 1e-9 and p.tp2 is None


def test_limit_moves_every_bar_even_while_pending():
    df = frame(DRIFT[:2])
    m = TL1Machine(LIM)
    first = step(m, df.iloc[:-1])
    acts = step(m, df, busy=True)                 # its own order makes the slot busy
    assert isinstance(acts[0], CancelOrder)
    moved = [a for a in acts if isinstance(a, PlaceLimit)][0].plan
    assert moved.entry > [a for a in first if isinstance(a, PlaceLimit)][0].plan.entry   # rising line


def test_close_through_line_kills_it():
    df = frame(BREAK)
    m = TL1Machine(LIM)
    acts = step(m, df)
    assert not any(isinstance(a, PlaceLimit) for a in acts) and m.dead_line is not None


def test_min_stop_floor_and_breakeven_targets():
    s = replace(LIM, TL1_STOP_ATR=0.0, TL1_BE_AT_R=1.0, TL1_TP_RR=3.0)
    m = TL1Machine(s)
    (o,) = [a for a in step(m, frame(DRIFT[:1])) if isinstance(a, PlaceLimit)]
    p = o.plan
    assert abs(p.entry - p.stop - 3.0) < 1e-9                       # $3 floor
    assert abs(p.tp1 - (p.entry + 3.0)) < 1e-9 and abs(p.tp2 - (p.entry + 9.0)) < 1e-9


def test_hours_filter():
    assert in_hours(5, ()) and in_hours(23, ((15, 23), (23, 1))) and in_hours(0, ((23, 1),))
    assert not in_hours(23, ((1, 23),)) and not in_hours(9, ((10, 23),))
    df = frame(DRIFT[:1])
    h = (df.index[-1] + FIVE).hour
    m = TL1Machine(replace(LIM, TL1_HOURS=(((h + 1) % 24, (h + 2) % 24),)))
    assert not any(isinstance(a, PlaceLimit) for a in step(m, df))


def test_breakeven_only_split():
    from config import for_strategy
    assert for_strategy(LIM).TP1_CLOSE_FRACTION == 0.0
    from core.risk import OrderPlan
    tr = TradeState(OrderPlan("long", 100.0, 97.0, 103.0, 109.0, 0.1, 3.0), pd.Timestamp("2026-01-01"),
                    can_split=True, close_fraction=0.0)
    tr.on_bar(103.5, 101.0, pd.Timestamp("2026-01-01 00:01"))     # 1R: stop to entry, nothing closed
    assert tr.stop == 100.0 and not tr.closed
    tr.on_bar(101.0, 99.9, pd.Timestamp("2026-01-01 00:02"))
    assert tr.closed and tr.realized_r() == 0.0


def test_limit_offset_sits_above_rising_line():
    df = frame(DRIFT[:1])
    base = [a for a in step(TL1Machine(LIM), df) if isinstance(a, PlaceLimit)][0].plan
    off = [a for a in step(TL1Machine(replace(LIM, TL1_LIMIT_OFFSET=1.0, TL1_LIMIT_OFFSET_ATR=0.1)), df)
           if isinstance(a, PlaceLimit)][0].plan
    assert abs(off.entry - (base.entry + 1.0 + 0.1 * atr14(df))) < 0.011
    assert abs((off.entry - off.stop) - (base.entry - base.stop)) < 1e-9          # same stop distance

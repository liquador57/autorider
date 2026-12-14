from dataclasses import replace

import pandas as pd

from config import load
from core.risk import SymbolSpec, size_lots
from core.setup import PlaceLimit
from core.snr1 import SNR1Machine
from tests.helpers import bars
from tests.test_snr1_structure import zigzag

S = load(STRATEGY="snr1", SNR1_STOP_BUFFER_ATR=0.0)   # fixed $ buffer; ATR buffer tested separately
SPEC = SymbolSpec(100, 0.01, 1.0, 0.01, 0.01, 50, 2)
FIVE = pd.Timedelta("5min")

# uptrend: lows 3836, 3842, 3852 (line slope $1/bar), highs 3860, 3866, 3872; bars 0..28
BASE = zigzag([3846, 3836, 3860, 3842, 3866, 3852, 3872, 3864], start="2026-07-17 00:00")
BREAK = [(3864, 3864.2, 3861.8, 3862), (3862, 3862.2, 3856.8, 3857)]           # bar 30 closes below line
PULLBACK = [(3857, 3861.5, 3856.8, 3860.4)]                                    # green, high within $1.50
ENGULF = [(3860.6, 3861.0, 3855.6, 3856.0)]                                    # bearish engulfing


def frame(*extra_rows):
    rows = [r for group in extra_rows for r in group]
    ext = bars(rows, BASE.index[-1] + FIVE, "5min")
    return pd.concat([BASE, ext])


def mirror(df, k=7700.0):
    out = pd.DataFrame({"open": k - df["open"], "high": k - df["low"], "low": k - df["high"],
                        "close": k - df["close"], "spread": df["spread"]}, index=df.index)
    return out


def run(df, s=S, start_bar=20, busy=False):
    m, acts = SNR1Machine(s), []
    for i in range(start_bar, len(df)):
        t = df.index[i] + FIVE
        if not m.wants_bar(t, busy):
            continue
        frames = {"5min": df.iloc[: i + 1], "1min": df.iloc[:0], "15min": df.iloc[:0]}
        acts += m.on_bar(t, frames, 1000.0, SPEC, 0.3, [0.3] * 60)
    return m, acts


def orders(acts):
    return [a for a in acts if isinstance(a, PlaceLimit)]


def test_full_short_setup_places_market_order():
    m, acts = run(frame(BREAK, PULLBACK, ENGULF))
    (o,) = orders(acts)
    p = o.plan
    assert p.direction == "short" and p.market is True
    assert p.entry == 3856.0
    assert p.stop == 3861.5 + S.SNR1_STOP_BUFFER
    assert p.tp1 == 3842 - 0.2                     # top of support zone 3835.8-3841.8
    assert p.lots == size_lots(1000.0, 3856.0, 3862.5, SPEC, 0.03)
    assert m.state.value == "placed"


RECLAIM = [(3857, 3864, 3856.8, 3863.5)]           # closes back above the line


def test_reclaim_does_not_cancel_by_default():
    s = replace(S, SNR1_STOP_BUFFER=1.0)                 # keeps this fixture above 1.5R; buffer isn't under test
    m, acts = run(frame(BREAK, RECLAIM, PULLBACK, ENGULF), s=s)
    (o,) = orders(acts)
    assert o.plan.stop == 3864 + 1.0                     # reclaim bar's high is part of the pullback
    assert not any("line_reclaimed" in getattr(a, "msg", "") for a in acts)


def test_reclaim_cancels_when_enabled():
    m, acts = run(frame(BREAK, RECLAIM, PULLBACK, ENGULF), s=replace(S, SNR1_CANCEL_ON_RECLAIM=True))
    assert orders(acts) == []
    assert any("line_reclaimed" in getattr(a, "msg", "") for a in acts)


def test_no_zone_skips():
    m, acts = run(frame(BREAK, PULLBACK, ENGULF), s=replace(S, SNR1_ZONE_WIDTH=0.5))
    assert orders(acts) == []
    assert m.skips[-1].reason == "no_zone"


def test_rr_below_1_5_skips():
    m, acts = run(frame(BREAK, PULLBACK, ENGULF), s=replace(S, SNR1_MIN_RR=3.0))
    assert orders(acts) == []
    assert m.skips[-1].reason == "rr_below_min"


def test_no_pullback_in_20_bars_resets():
    drift = [(3857 - k, 3857.2 - k, 3855.8 - k, 3856 - k) for k in range(21)]
    m, acts = run(frame(BREAK, drift))
    assert orders(acts) == []
    assert any("no_pullback" in getattr(a, "msg", "") for a in acts)
    assert m.state.value == "watch"


def test_long_mirror():
    m, acts = run(mirror(frame(BREAK, PULLBACK, ENGULF)))
    (o,) = orders(acts)
    p = o.plan
    assert p.direction == "long" and p.market is True
    assert p.entry == 7700 - 3856.0
    assert p.stop == 7700 - 3861.5 - S.SNR1_STOP_BUFFER
    assert abs(p.tp1 - (7700 - 3841.8)) < 1e-9


def test_wants_bar_gating():
    m = SNR1Machine(S)
    assert m.wants_bar(pd.Timestamp("2026-07-17 10:05"), busy=False)
    assert not m.wants_bar(pd.Timestamp("2026-07-17 10:07"), busy=False)
    assert not m.wants_bar(pd.Timestamp("2026-07-17 10:05"), busy=True)
    m.notify_filled()
    assert not m.wants_bar(pd.Timestamp("2026-07-17 10:05"), busy=False)
    m.notify_closed()
    assert m.state.value == "watch"


def atr14(df):
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return float(tr.iloc[-14:].mean())


def test_atr_buffer_sets_stop_from_5m_atr():
    s = replace(S, SNR1_STOP_BUFFER_ATR=0.1)
    df = frame(BREAK, PULLBACK, ENGULF)
    _, acts = run(df, s)
    (o,) = orders(acts)
    assert abs(o.plan.stop - (3861.5 + 0.1 * atr14(df))) < 1e-9


def test_atr_buffer_long_mirror():
    s = replace(S, SNR1_STOP_BUFFER_ATR=0.1)
    df = mirror(frame(BREAK, PULLBACK, ENGULF))
    _, acts = run(df, s)
    (o,) = orders(acts)
    assert abs(o.plan.stop - (7700 - 3861.5 - 0.1 * atr14(df))) < 1e-9


def test_atr_buffer_is_live_default():
    assert load(STRATEGY="snr1").SNR1_STOP_BUFFER_ATR == 0.25


def test_no_confirm_enters_on_touch_bar():
    s = replace(S, SNR1_CONFIRM=False)
    m, acts = run(frame(BREAK, PULLBACK), s=s)
    (o,) = orders(acts)
    assert o.plan.direction == "short" and o.plan.entry == 3860.4      # pullback bar close, no engulfing
    _, acts2 = run(frame(BREAK, PULLBACK))                              # default waits for the engulfing
    assert orders(acts2) == []

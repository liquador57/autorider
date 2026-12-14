from dataclasses import replace
from types import SimpleNamespace

import pandas as pd

import core.zonebounce as zbmod
from config import load
from core.setup import PlaceLimit
from core.snr1_structure import SRZone
from core.zonebounce import ZBState, ZoneBounceMachine

S = load(STRATEGY="snr1.1")
S0 = replace(S, ZB_TREND_EMA=0)   # older tests: no D1 frame, filter off
SPEC = SimpleNamespace(tick_size=0.01, tick_value=1.0, volume_step=0.01, volume_min=0.01, volume_max=100.0)
SUPPORT = SRZone(top=3800.0, bottom=3795.0, touches=3)
RESIST = SRZone(top=3830.0, bottom=3825.0, touches=3)


def frame(rows):
    idx = pd.date_range("2026-11-19 10:00", periods=len(rows), freq="5min")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(spread=0.3)


def run(rows, zones, monkeypatch, s=S0):
    monkeypatch.setattr(zbmod, "sr_zones", lambda *a, **k: zones)
    m = ZoneBounceMachine(s)
    df = frame(rows)
    acts = m.on_bar(df.index[-1] + pd.Timedelta("5min"), {"5min": df}, 1000.0, SPEC, 0.3, [])
    return m, [a for a in acts if isinstance(a, PlaceLimit)]


# bearish candle dips into support, then a bullish engulfing closes above the zone top
LONG = [(3806, 3807, 3804, 3805), (3805, 3805.5, 3799, 3801), (3800.5, 3806, 3800, 3805.5)]


def test_long_bounce_off_support(monkeypatch):
    m, (o,) = run(LONG, [SUPPORT, RESIST], monkeypatch)
    p = o.plan
    assert p.direction == "long" and p.market and p.entry == 3805.5
    assert p.stop == 3799 - S.ZB_STOP_BUFFER                    # pair low - $1.50
    assert p.tp1 == RESIST.bottom and m.state == ZBState.PLACED


def test_short_bounce_off_resistance(monkeypatch):
    rows = [(7600 - o, 7600 - l, 7600 - h, 7600 - c) for o, h, l, c in LONG]     # mirror around 3800
    m, (o,) = run(rows, [SRZone(7600 - 3825, 7600 - 3830, 3), SRZone(7600 - 3795, 7600 - 3800, 3)], monkeypatch)
    p = o.plan
    assert p.direction == "short" and p.entry == 7600 - 3805.5
    assert p.stop == 7600 - 3799 + S.ZB_STOP_BUFFER
    assert p.tp1 == 7600 - 3825


def test_no_engulfing_no_trade(monkeypatch):
    rows = LONG[:2] + [(3801, 3804, 3800, 3803)]                 # closes above zone but does not engulf
    _, orders = run(rows, [SUPPORT, RESIST], monkeypatch)
    assert orders == []


def test_target_too_close_skips(monkeypatch):
    near = SRZone(top=3812.0, bottom=3810.0, touches=3)         # 4.5 away vs 8 risk -> < 1.5R
    m, orders = run(LONG, [SUPPORT, near], monkeypatch)
    assert orders == [] and m.skips[-1].reason == "rr_below_min" and m.state == ZBState.WATCH


def test_uses_zb_risk_and_min_touches(monkeypatch):
    seen = {}
    monkeypatch.setattr(zbmod, "sr_zones", lambda *a, **k: seen.setdefault("args", a) and [SUPPORT, RESIST])
    m = ZoneBounceMachine(S0)
    df = frame(LONG)
    (_, o) = m.on_bar(df.index[-1] + pd.Timedelta("5min"), {"5min": df}, 1000.0, SPEC, 0.3, [])
    assert seen["args"][-1] == S.ZB_MIN_TOUCHES == 3
    money = (o.plan.entry - o.plan.stop) / SPEC.tick_size * SPEC.tick_value * o.plan.lots
    assert money <= 1000.0 * S.ZB_RISK_PCT + 1e-9 and S.ZB_RISK_PCT == 0.01


# ---------------------------------------------------------------- D1 trend filter (ZB_TREND_EMA)
def d1(closes, end="2026-11-18"):
    idx = pd.date_range(end=end, periods=len(closes), freq="D")
    return pd.DataFrame({"open": closes, "high": closes, "low": closes, "close": closes}, index=idx)


def run_trend(rows, zones, monkeypatch, d1_frame, ema=3):
    s = replace(S, ZB_TREND_EMA=ema)
    monkeypatch.setattr(zbmod, "sr_zones", lambda *a, **k: zones)
    m = ZoneBounceMachine(s)
    df = frame(rows)
    frames = {"5min": df} if d1_frame is None else {"5min": df, "1d": d1_frame}
    acts = m.on_bar(df.index[-1] + pd.Timedelta("5min"), frames, 1000.0, SPEC, 0.3, [])
    return m, [a for a in acts if isinstance(a, PlaceLimit)]


UP = [3700.0] * 5 + [3750.0, 3800.0]      # last close above EMA
DOWN = [3900.0] * 5 + [3850.0, 3800.0]    # last close below EMA


def test_trend_filter_allows_long_in_uptrend(monkeypatch):
    _, orders = run_trend(LONG, [SUPPORT, RESIST], monkeypatch, d1(UP))
    assert len(orders) == 1 and orders[0].plan.direction == "long"


def test_trend_filter_blocks_long_in_downtrend(monkeypatch):
    m, orders = run_trend(LONG, [SUPPORT, RESIST], monkeypatch, d1(DOWN))
    assert orders == [] and m.state == ZBState.WATCH
    assert m.skips[-1].reason == "htf_trend"


def test_trend_filter_needs_d1_data(monkeypatch):
    m, orders = run_trend(LONG, [SUPPORT, RESIST], monkeypatch, None)
    assert orders == [] and m.skips[-1].reason == "htf_trend_no_data"
    m, orders = run_trend(LONG, [SUPPORT, RESIST], monkeypatch, d1(UP[:2]))   # fewer bars than the EMA
    assert orders == [] and m.skips[-1].reason == "htf_trend_no_data"


def test_trend_filter_off_ignores_d1(monkeypatch):
    _, orders = run_trend(LONG, [SUPPORT, RESIST], monkeypatch, d1(DOWN), ema=0)
    assert len(orders) == 1


def test_default_is_d1_ema50():
    assert S.ZB_TREND_EMA == 50

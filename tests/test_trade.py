import pandas as pd
from core.risk import OrderPlan
from core.trade import TradeState, TP1Hit, TP2Hit, StopHit, BreakevenHit

T = pd.Timestamp
LONG = OrderPlan("long", 2402.0, 2399.0, 2420.0, 2430.0, 0.06, 6.0)
SHORT = OrderPlan("short", 2418.0, 2421.0, 2410.0, None, 0.06, 8 / 3)


def test_trade_tp1_then_be():
    tr = TradeState(LONG, T("2026-07-17 12:30"))
    assert isinstance(tr.on_bar(2421, 2401, T("2026-07-17 12:40"))[0], TP1Hit)
    assert tr.stop == 2402.0
    assert isinstance(tr.on_bar(2410, 2401.9, T("2026-07-17 12:50"))[0], BreakevenHit)
    assert tr.closed and tr.realized_r() == 3.0


def test_trade_tp1_then_tp2():
    tr = TradeState(LONG, T("2026-07-17 12:30"))
    tr.on_bar(2421, 2401, T("2026-07-17 12:40"))
    assert isinstance(tr.on_bar(2431, 2405, T("2026-07-17 12:50"))[0], TP2Hit)
    assert abs(tr.realized_r() - (0.5 * 6.0 + 0.5 * (28 / 3))) < 1e-9


def test_same_bar_stop_and_tp_is_stop():
    tr = TradeState(LONG, T("2026-07-17 12:30"))
    ev = tr.on_bar(2421, 2398, T("2026-07-17 12:40"))
    assert isinstance(ev[0], StopHit) and tr.closed and tr.realized_r() == -1.0


def test_no_tp2_closes_all_at_tp1():
    tr = TradeState(SHORT, T("2026-07-17 12:30"))
    tr.on_bar(2419, 2409.5, T("2026-07-17 12:40"))
    assert tr.closed and abs(tr.realized_r() - 8 / 3) < 1e-9


def test_unsplittable_lot_closes_all_at_tp1():
    tr = TradeState(LONG, T("2026-07-17 12:30"), can_split=False)
    tr.on_bar(2421, 2401, T("2026-07-17 12:40"))
    assert tr.closed and tr.realized_r() == 6.0


def test_early_breakeven_moves_stop_next_bar():
    tr = TradeState(LONG, T("2026-07-17 12:30"), be_trigger=2405.0, be_stop=2401.0)   # trigger +1R, stop -1/3R
    assert tr.on_bar(2405.5, 2403, T("2026-07-17 12:40")) == [] and tr.stop == 2401.0
    (ev,) = tr.on_bar(2404, 2400.5, T("2026-07-17 12:50"))
    assert isinstance(ev, StopHit) and tr.closed and abs(tr.realized_r() + 1 / 3) < 1e-9


def test_early_breakeven_short_and_tp1_keeps_tighter_stop():
    tr = TradeState(SHORT, T("2026-07-17 12:30"), be_trigger=2415.0, be_stop=2417.0)   # lock +1/3R
    tr.on_bar(2418.5, 2414.5, T("2026-07-17 12:40"))
    assert tr.stop == 2417.0
    tr2 = TradeState(LONG, T("2026-07-17 12:30"), be_trigger=2405.0, be_stop=2403.0)
    tr2.on_bar(2406, 2403.5, T("2026-07-17 12:40"))
    tr2.on_bar(2421, 2404, T("2026-07-17 12:50"))                                   # TP1: stop stays at +1/3R
    assert tr2.tp1_done and tr2.stop == 2403.0


def test_be_levels_from_settings():
    from dataclasses import replace
    from backtest.engine import be_levels
    from config import load
    s = load(STRATEGY="snr1")
    assert be_levels(LONG, s) == {}
    assert be_levels(LONG, replace(s, BE_TRIGGER_R=1.0, BE_LOCK_R=-0.5)) == {"be_trigger": 2405.0, "be_stop": 2400.5}
    assert be_levels(SHORT, replace(s, BE_TRIGGER_TP1=0.5, BE_LOCK_USD=0.46)) == {"be_trigger": 2414.0, "be_stop": 2417.54}


def test_be_levels_rejects_lock_past_trigger():
    import pytest
    from dataclasses import replace
    from backtest.engine import be_levels
    from config import load
    s = load(STRATEGY="snr1")
    with pytest.raises(ValueError):
        be_levels(LONG, replace(s, BE_TRIGGER_R=0.5, BE_LOCK_R=1.0))     # lock above trigger = free profit
    with pytest.raises(ValueError):
        be_levels(SHORT, replace(s, BE_TRIGGER_R=1.0, BE_LOCK_R=-1.5))   # lock beyond the original stop


def test_unclear_order_checks_ticks_for_breakeven_bar(monkeypatch):
    """Bar hits the BE trigger and dips back to the BE stop, TP1 not reached: order must come from ticks."""
    from dataclasses import replace
    import backtest.ticks as ticks
    from backtest.engine import _unclear_order
    from config import load
    s = replace(load(STRATEGY="snr1"), BT_TICK_RESOLVE=True, BT_TICK_FETCH=False)
    tr = TradeState(LONG, T("2026-11-19 10:00"), be_trigger=2403.5, be_stop=2402.0)
    monkeypatch.setattr(ticks, "low_first", lambda t, fetch=True: False)
    bar = {"open": 2402.5, "high": 2404.0, "low": 2401.8, "close": 2402.6}
    assert _unclear_order(s, T("2026-11-19 10:01"), tr, bar, 0.3) is False
    calm = {"open": 2402.5, "high": 2403.0, "low": 2402.2, "close": 2402.6}
    assert _unclear_order(s, T("2026-11-19 10:01"), tr, calm, 0.3) is None

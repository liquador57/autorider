from types import SimpleNamespace

import pandas as pd

import live.broker as broker
import live.engine as engine
from config import load
from core.risk import OrderPlan
from core.setup import PlaceLimit
from core.snr1 import SNR1Machine
from tests.helpers import bars


class FakeMT5:
    TRADE_ACTION_DEAL, TRADE_ACTION_PENDING = 1, 5
    ORDER_TYPE_BUY, ORDER_TYPE_SELL, ORDER_TYPE_BUY_LIMIT, ORDER_TYPE_SELL_LIMIT = 0, 1, 2, 3
    ORDER_TIME_GTC, ORDER_FILLING_FOK, ORDER_FILLING_IOC, ORDER_FILLING_RETURN = 0, 0, 1, 2
    TRADE_RETCODE_DONE, TRADE_RETCODE_PLACED = 10009, 10008

    def __init__(self, bid, ask):
        self.tick = SimpleNamespace(bid=bid, ask=ask)
        self.sent = []

    def symbol_info_tick(self, symbol):
        return self.tick

    def symbol_info(self, symbol):
        return SimpleNamespace(filling_mode=1)

    def order_send(self, req):
        self.sent.append(req)
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=42, comment="")


def test_market_plan_sends_deal(monkeypatch):
    fake = FakeMT5(bid=3856.0, ask=3856.3)
    monkeypatch.setattr(broker, "_mt5", lambda: fake)
    plan = OrderPlan("short", 3860.0, 3862.5, 3841.8, None, 0.13, 2.0, market=True)  # bid below entry: not "through"
    assert broker.place_limit(plan, load(), plan.tp1) == 42
    req = fake.sent[-1]
    assert req["action"] == fake.TRADE_ACTION_DEAL and req["type"] == fake.ORDER_TYPE_SELL
    assert req["price"] == 3856.0 and req["sl"] == 3862.5


def test_limit_plan_unchanged(monkeypatch):
    fake = FakeMT5(bid=3856.0, ask=3856.3)
    monkeypatch.setattr(broker, "_mt5", lambda: fake)
    plan = OrderPlan("short", 3860.0, 3862.5, 3841.8, None, 0.13, 2.0)
    broker.place_limit(plan, load(), plan.tp1)
    req = fake.sent[-1]
    assert req["action"] == fake.TRADE_ACTION_PENDING and req["price"] == 3860.0


def _bare_engine(s):
    eng = object.__new__(engine.LiveEngine)
    eng.s, eng.machines, eng.news = s, [], []
    d1 = bars([(3850, 3890, 3836, 3860)] * 3, "2026-11-16", "D")
    eng._bars = lambda tf, n, now: d1
    return eng


def test_snr1_new_day_keeps_machine_and_skips_bias(monkeypatch, tmp_path):
    s = load(STRATEGY="snr1", DATA_DIR=tmp_path)
    monkeypatch.setattr(engine, "get_bias", lambda *a, **k: (_ for _ in ()).throw(AssertionError("bias called")))
    monkeypatch.setattr(engine, "fetch_week", lambda s: [])
    eng = _bare_engine(s)
    eng._new_day(pd.Timestamp("2026-11-19"), pd.Timestamp("2026-11-19 01:00"))
    (m,) = eng.machines
    assert isinstance(m, SNR1Machine) and eng.bias == "n/a" and eng.levels is not None
    eng._new_day(pd.Timestamp("2026-11-20"), pd.Timestamp("2026-11-20 01:00"))
    assert eng.machines == [m]                     # same machine object survives the day change


def test_fill_price_used_for_breakeven_and_risk(monkeypatch, tmp_path):
    s = load(STRATEGY="snr1", DATA_DIR=tmp_path)
    eng = _bare_engine(s)
    eng.spec = SimpleNamespace(tick_size=0.01, tick_value=1.0, volume_step=0.01, volume_min=0.01)
    eng.limits = engine.DailyLimits(s)
    m = SNR1Machine(s)
    plan = OrderPlan("short", 3856.0, 3862.5, 3841.8, None, 0.13, 2.0, market=True)
    eng.trade, eng.pending = {}, {"main": {"machine": m, "plan": plan, "ticket": 42, "split": True}}
    pos = SimpleNamespace(ticket=7, volume=0.13, price_open=3855.4)
    monkeypatch.setattr(engine.broker, "orders", lambda s: [])
    monkeypatch.setattr(engine.broker, "positions", lambda s: [pos])
    eng._check_pending(pd.Timestamp("2026-11-19 10:00"))
    assert eng.trade["main"]["entry"] == 3855.4                    # breakeven = real fill
    assert abs(eng.trade["main"]["money_risk"] - (3862.5 - 3855.4) / 0.01 * 0.13) < 1e-9
    assert eng.pending == {}


# ------------------------------------------------------------------ SNR1.1: one slot per machine
def _snr11_engine(monkeypatch, tmp_path):
    from core.zonebounce import ZoneBounceMachine
    s = load(STRATEGY="snr1.1", DATA_DIR=tmp_path)
    monkeypatch.setattr(engine, "fetch_week", lambda s: [])
    eng = _bare_engine(s)
    eng.spec = SimpleNamespace(tick_size=0.01, tick_value=1.0, volume_step=0.01, volume_min=0.01)
    eng.limits = engine.DailyLimits(s)
    eng.trade, eng.pending = {}, {}
    eng._new_day(pd.Timestamp("2026-11-19"), pd.Timestamp("2026-11-19 01:00"))
    snr, zb = eng.machines
    assert isinstance(snr, SNR1Machine) and isinstance(zb, ZoneBounceMachine)
    return s, eng, snr, zb


def test_snr11_slots_are_independent(monkeypatch, tmp_path):
    s, eng, snr, zb = _snr11_engine(monkeypatch, tmp_path)
    assert s.MAX_OPEN_TRADES == 2
    eng.trade["both"] = {"position_id": 1}
    assert eng._busy(snr) and not eng._busy(zb)                 # SNR1 in a trade doesn't block zone bounce
    eng.pending["zb"] = {"machine": zb}
    assert eng._busy(zb)


def test_snr11_places_both_and_matches_fills_by_ticket(monkeypatch, tmp_path):
    s, eng, snr, zb = _snr11_engine(monkeypatch, tmp_path)
    tickets = iter([101, 202])
    monkeypatch.setattr(engine.broker, "place_limit", lambda plan, s, tp: next(tickets))
    t = pd.Timestamp("2026-11-19 10:05")
    eng._act(snr, PlaceLimit(OrderPlan("short", 3856.0, 3862.5, 3841.8, None, 0.13, 2.0, market=True)), t)
    eng._act(zb, PlaceLimit(OrderPlan("long", 3850.0, 3846.0, 3860.0, None, 0.02, 2.5, market=True)), t)
    assert set(eng.pending) == {"both", "zb"}
    p_zb = SimpleNamespace(ticket=202, volume=0.02, price_open=3850.2)
    p_snr = SimpleNamespace(ticket=101, volume=0.13, price_open=3855.9)
    monkeypatch.setattr(engine.broker, "orders", lambda s: [])
    monkeypatch.setattr(engine.broker, "positions", lambda s: [p_zb, p_snr])
    eng._check_pending(t)
    assert eng.trade["both"]["position_id"] == 101 and eng.trade["zb"]["position_id"] == 202
    # SNR1's position closes; zone bounce stays open
    monkeypatch.setattr(engine.broker, "positions", lambda s: [p_zb])
    monkeypatch.setattr(engine.broker, "position_profit", lambda pid: -84.5)
    eng._manage_trade(SimpleNamespace(bid=3851.0, ask=3851.3), t)
    assert set(eng.trade) == {"zb"} and snr.state.value == "watch"


def test_snr11_zone_bounce_stops_after_any_loss(monkeypatch, tmp_path):
    s, eng, snr, zb = _snr11_engine(monkeypatch, tmp_path)
    monkeypatch.setattr(engine.broker, "place_limit", lambda plan, s, tp: 7)
    t = pd.Timestamp("2026-11-19 10:05")
    eng.limits.record_close(t, -1.0)                              # an SNR1 loss today
    eng._act(zb, PlaceLimit(OrderPlan("long", 3850.0, 3846.0, 3860.0, None, 0.02, 2.5, market=True)), t)
    assert eng.pending == {}
    eng._act(snr, PlaceLimit(OrderPlan("short", 3856.0, 3862.5, 3841.8, None, 0.13, 2.0, market=True)), t)
    assert set(eng.pending) == {"both"}                         # SNR1 itself is not capped


def test_snr11_recover_puts_positions_back_in_their_slots(monkeypatch, tmp_path):
    from live import journal
    s = load(STRATEGY="snr1.1", DATA_DIR=tmp_path)
    journal.append(s, {"type": "filled", "slot": "zb", "ticket": 202, "direction": "long", "entry": 3850.2,
                       "tp1": 3860.0, "money_risk": 8.0})
    eng = _bare_engine(s)
    eng.limits, eng.trade, eng.pending = engine.DailyLimits(s), {}, {}
    monkeypatch.setattr(engine.broker, "orders", lambda s: [])
    monkeypatch.setattr(engine.broker, "positions",
                        lambda s: [SimpleNamespace(ticket=202, volume=0.02, price_open=3850.2),
                                   SimpleNamespace(ticket=999, volume=0.1, price_open=3800.0)])
    eng._recover()
    assert eng.trade["zb"]["position_id"] == 202 and eng.trade["adopted-999"]["position_id"] == 999


def test_tl1_new_day_uses_tl1_machine(monkeypatch, tmp_path):
    from core.tl1 import TL1Machine
    s = load(STRATEGY="tl1", DATA_DIR=tmp_path)
    monkeypatch.setattr(engine, "get_bias", lambda *a, **k: (_ for _ in ()).throw(AssertionError("bias called")))
    monkeypatch.setattr(engine, "fetch_week", lambda s: [])
    eng = _bare_engine(s)
    eng._new_day(pd.Timestamp("2026-11-19"), pd.Timestamp("2026-11-19 01:00"))
    (m,) = eng.machines
    assert isinstance(m, TL1Machine) and eng.bias == "n/a"
    eng._new_day(pd.Timestamp("2026-11-20"), pd.Timestamp("2026-11-20 01:00"))
    assert eng.machines == [m]


def test_tp1_with_zero_fraction_only_moves_stop(monkeypatch, tmp_path):
    """SNR1_PARTIAL off (fraction 0): live must match the backtest - no close at TP1, stop to entry, run to TP2."""
    from dataclasses import replace
    s = replace(load(STRATEGY="snr1", DATA_DIR=tmp_path), TP1_CLOSE_FRACTION=0.0)
    eng = _bare_engine(s)
    eng.spec = SimpleNamespace(tick_size=0.01, tick_value=1.0, volume_step=0.01, volume_min=0.01)
    eng.limits = engine.DailyLimits(s)
    pos = SimpleNamespace(ticket=7, volume=0.10)
    eng.trade = {"main": {"position_id": 7, "direction": "long", "split": True, "tp1_done": False, "tp1": 3610.0,
                          "volume0": 0.10, "entry": 3600.0, "machine": None, "money_risk": 50.0, "news": False}}
    calls = []
    monkeypatch.setattr(engine.broker, "partial_close", lambda *a: calls.append("close"))
    monkeypatch.setattr(engine.broker, "move_sl", lambda p, sl, s: calls.append(("sl", sl)))
    eng._manage_one("main", [pos], SimpleNamespace(bid=3611.0, ask=3611.3), pd.Timestamp("2026-11-19 10:00"))
    assert calls == [("sl", 3600.0)] and eng.trade["main"]["tp1_done"]


def test_step_fetches_full_history_only_on_new_minute(tmp_path):
    import numpy as np
    s = load(STRATEGY="snr1", DATA_DIR=tmp_path)
    eng = object.__new__(engine.LiveEngine)
    eng.s, eng.machines, eng.trade, eng.pending, eng.point = s, [], {}, {}, 0.01
    eng.last_t, eng.day = None, pd.Timestamp("2026-11-19")
    t0 = int(pd.Timestamp("2026-11-19 10:00").timestamp())
    dt = [("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"), ("close", "f8"),
          ("tick_volume", "i8"), ("spread", "i4"), ("real_volume", "i8")]
    calls = []

    class M:
        TIMEFRAME_M1, TIMEFRAME_M5, TIMEFRAME_M15, TIMEFRAME_D1 = 1, 5, 15, 1440
        now = t0 + 61                                      # bar 10:00 just closed, 10:01 forming

        def symbol_info_tick(self, sym):
            return SimpleNamespace(time=self.now, bid=1.0, ask=1.1)

        def copy_rates_from_pos(self, sym, tf, start, n):
            calls.append((tf, n))
            last = (self.now // 60) * 60
            return np.array([(last - 60 * k, 1, 2, 0, 1, 1, 30, 0) for k in range(n)][::-1], dtype=dt)

        def account_info(self):
            return SimpleNamespace(balance=1000.0)

    eng.mt5 = M()
    eng.step()
    full = [c for c in calls if c[1] > 2]
    assert full                                            # first minute: full fetch
    calls.clear()
    eng.mt5.now += 5                                       # same minute, 5 s later
    eng.step()
    assert all(n <= 2 for _, n in calls)                   # only the cheap new-bar probe
    calls.clear()
    eng.mt5.now += 60                                      # next minute
    eng.step()
    assert any(n > 2 for _, n in calls)

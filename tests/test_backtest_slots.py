"""Backtest engine with one trade slot per machine (SNR1.1)."""
from dataclasses import replace

import pandas as pd

import backtest.engine as eng
from config import load
from core.risk import OrderPlan, SymbolSpec
from core.setup import PlaceLimit
from tests.helpers import NO_COSTS, bars

SPEC = SymbolSpec(100, 0.01, 1.0, 0.01, 0.01, 50, 2)
D1 = bars([(3000, 3010, 2990, 3000)], "2026-07-16", "D")
# 10:00-10:59 flat at 3000, 11:00 spike to 3020 (hits every TP), then flat
M1 = pd.concat([bars([(3000, 3000.2, 2999.8, 3000)] * 60, "2026-07-17 10:00", "1min"),
                bars([(3000, 3020, 3000, 3019)], "2026-07-17 11:00", "1min"),
                bars([(3019, 3019.2, 3018.8, 3019)] * 10, "2026-07-17 11:01", "1min")])


class FakeMachine:
    """Places one market long at `at` (bar close time), then waits."""

    def __init__(self, name, at, loss_cap=None):
        self.direction, self.at, self.skips, self.done = name, pd.Timestamp(at), [], False
        self.filled = self.closed = 0
        if loss_cap is not None:
            self.loss_cap = loss_cap

    def wants_bar(self, t, busy):
        return not busy and not self.done

    def on_bar(self, t, frames, balance, spec, spread_now, spread_recent):
        if pd.Timestamp(t) != self.at:
            return []
        self.done = True
        return [PlaceLimit(OrderPlan("long", 3000.0, 2990.0, 3015.0, None, 0.1, 1.5, market=True))]

    def notify_filled(self):
        self.filled += 1

    def notify_closed(self):
        self.closed += 1

    def rearm(self, why=""):
        self.done = True
        return []


def _run(monkeypatch, strategy, machines):
    s = load(STRATEGY=strategy, **NO_COSTS)
    monkeypatch.setattr(eng, "_machines_for", lambda _s: machines)
    return eng.run_backtest(M1, D1, SPEC, s, bias_lookup=lambda d: "n/a")


def test_snr1_1_holds_two_trades_at_once(monkeypatch):
    a, b = FakeMachine("both", "2026-07-17 10:05"), FakeMachine("zb", "2026-07-17 10:10")
    res = _run(monkeypatch, "snr1.1", [a, b])
    assert len(res.trades) == 2
    t1, t2 = sorted(res.trades, key=lambda tr: tr.opened)
    assert t2.opened < t1.closed                       # overlapping
    assert {t1.slot, t2.slot} == {"both", "zb"}
    assert a.filled == a.closed == b.filled == b.closed == 1


def test_single_slot_strategy_still_one_at_a_time(monkeypatch):
    a, b = FakeMachine("both", "2026-07-17 10:05"), FakeMachine("zb", "2026-07-17 10:10")
    res = _run(monkeypatch, "snr1", [a, b])
    assert len(res.trades) == 1 and res.trades[0].slot == "main"
    assert b.filled == 0                               # b was busy-blocked at 10:10


def test_same_slot_never_holds_two(monkeypatch):
    a, b = FakeMachine("zb", "2026-07-17 10:05"), FakeMachine("zb", "2026-07-17 10:10")
    res = _run(monkeypatch, "snr1.1", [a, b])
    assert len(res.trades) == 1


def test_loss_cap_blocks_machine_after_a_loss(monkeypatch):
    s = replace(load(STRATEGY="snr1.1", **NO_COSTS))
    m1 = pd.concat([bars([(3000, 3000.2, 2999.8, 3000)] * 20, "2026-07-17 10:00", "1min"),
                    bars([(3000, 3000, 2980, 2985)], "2026-07-17 10:20", "1min"),      # stops the first trade
                    bars([(2985, 2985.2, 2984.8, 2985)] * 30, "2026-07-17 10:21", "1min")])
    a = FakeMachine("both", "2026-07-17 10:05")
    b = FakeMachine("zb", "2026-07-17 10:30", loss_cap=1)
    monkeypatch.setattr(eng, "_machines_for", lambda _s: [a, b])
    res = eng.run_backtest(m1, D1, SPEC, s, bias_lookup=lambda d: "n/a")
    assert len(res.trades) == 1 and res.trades[0].r < 0
    assert b.filled == 0
    assert any(sk.reason == "zb_loss_cap" for sk in res.skips)


def test_machines_get_only_closed_daily_bars(monkeypatch):
    seen = []

    class Spy(FakeMachine):
        def on_bar(self, t, frames, *a):
            seen.append((pd.Timestamp(t), frames["1d"].index[-1]))
            return []

    d1 = bars([(3000, 3010, 2990, 3000)] * 3, "2026-07-15", "D")      # 15th, 16th, 17th (17th still open)
    monkeypatch.setattr(eng, "_machines_for", lambda _s: [Spy("both", "2026-07-17 10:05")])
    eng.run_backtest(M1, d1, SPEC, load(STRATEGY="snr1.1", **NO_COSTS), bias_lookup=lambda d: "n/a")
    assert seen and all(last == pd.Timestamp("2026-07-16") for _, last in seen)

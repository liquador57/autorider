"""Backtest cost model: spread by hour, slippage, swap (backtest/engine.py)."""
from dataclasses import replace

import pandas as pd

from backtest import engine as eng
from config import load
from core.risk import OrderPlan, SymbolSpec
from core.trade import TradeState
from tests.helpers import NO_COSTS, bars

SPEC = SymbolSpec(100, 0.01, 1.0, 0.01, 0.01, 50, 2)


def test_spread_table_raises_bar_spread_by_server_hour_only():
    s = replace(load(**NO_COSTS), COST_SPREAD_BY_HOUR=tuple([0.5] * 23 + [2.0]))
    m1 = bars([(1, 1, 1, 1)] * 3, "2026-07-17 22:59", "1min", spread=0.6)
    out = eng.apply_spread_table(m1, s)
    assert list(out["spread"]) == [0.6, 2.0, 2.0]       # 22:59 keeps bar 0.6 > 0.5; 23:00 -> 2.0


def test_spread_table_empty_is_off():
    m1 = bars([(1, 1, 1, 1)], "2026-07-17 10:00", "1min", spread=0.3)
    assert eng.apply_spread_table(m1, load(**NO_COSTS)) is m1


def test_rollovers_count_weekdays_and_triple_wednesday():
    t = pd.Timestamp
    assert eng.rollovers(t("2026-07-14 10:00"), t("2026-07-14 23:00"), 2) == 0      # same day
    assert eng.rollovers(t("2026-07-14 10:00"), t("2026-07-15 01:00"), 2) == 1      # Tue -> Wed
    assert eng.rollovers(t("2026-07-15 10:00"), t("2026-07-16 01:00"), 2) == 3      # Wed rollover x3
    assert eng.rollovers(t("2026-07-17 10:00"), t("2026-07-20 02:00"), 2) == 1      # Fri -> Mon


def _closed_trade(direction, exit_price, opened="2026-07-14 10:00", closed="2026-07-14 11:00"):
    long = direction == "long"
    plan = OrderPlan(direction, 100.0, 98.0 if long else 102.0, 104.0 if long else 96.0, None, 1.0, 2.0)
    tr = TradeState(plan, pd.Timestamp(opened), can_split=False)
    tr.force_close(exit_price, pd.Timestamp(closed))
    return tr


def test_slippage_hits_stop_exits_not_targets():
    s = replace(load(**NO_COSTS), COST_SLIPPAGE=0.2)
    stop = _closed_trade("long", 98.0)
    target = _closed_trade("long", 104.0)
    assert abs(eng.cost_r(stop, stop.closed_at, s, SPEC)[0] + 0.1) < 1e-9     # 0.2 / $2 risk
    assert eng.cost_r(target, target.closed_at, s, SPEC)[0] == 0.0


def test_swap_charged_per_night_in_r():
    s = replace(load(**NO_COSTS), COST_SWAP_LONG=-50.0)
    tr = _closed_trade("long", 104.0, closed="2026-07-15 01:00")             # 1 night
    # 1 lot x -$50 / ($2 x 100 oz = $200 risk) = -0.25R
    assert abs(eng.cost_r(tr, tr.closed_at, s, SPEC)[1] + 0.25) < 1e-9
    assert eng.cost_r(_closed_trade("short", 96.0, closed="2026-07-15 01:00"),
                      pd.Timestamp("2026-07-15 01:00"), s, SPEC)[1] == 0.0

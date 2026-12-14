import pandas as pd
from config import load
from core.risk import SymbolSpec, size_lots, build_plan, OrderPlan, Skip, spread_ok, DailyLimits
from core.structure import Zone, Sweep

S = load()
T = pd.Timestamp
STD = SymbolSpec(contract_size=100, tick_size=0.01, tick_value=1.0, volume_min=0.01,
                 volume_step=0.01, volume_max=50, digits=2)
CENT = SymbolSpec(contract_size=1, tick_size=0.01, tick_value=0.01, volume_min=0.01,
                  volume_step=0.01, volume_max=1000, digits=2)
SWEEP = Sweep(T("2026-07-17 12:00"), "long", 2400.0, 2390.0, 5.0)


def test_size_standard():
    assert size_lots(1000, 2000, 1995, STD) == 0.04


def test_size_rounds_down():
    # 20 / (3.7/0.01*1) = 0.054 -> 0.05
    assert size_lots(1000, 2000, 1996.3, STD) == 0.05


def test_min_lot_over_risk_skips():
    assert size_lots(100, 2000, 1985, STD) == 0.0
    ob = Zone(2000.0, 1985.5, T("2026-07-17 12:05"))
    plan = build_plan("long", ob, SWEEP, [2040.0, 2050.0], 100, STD, S)
    assert isinstance(plan, Skip) and plan.reason == "min_lot_exceeds_risk"


def test_cent_account_sizes_in_account_currency():
    lots = size_lots(1000, 2000, 1995, CENT)       # balance in USC
    assert lots > 0
    loss = 5 / CENT.tick_size * CENT.tick_value * lots
    assert loss <= 20 + 1e-9


def test_plan_long_basic():
    ob = Zone(2402.0, 2399.5, T("2026-07-17 12:05"))
    plan = build_plan("long", ob, SWEEP, [2410.0, 2420.0], 1000, STD, S)
    assert isinstance(plan, OrderPlan)
    assert plan.entry == 2402.0 and plan.stop == 2399.0
    assert (plan.tp1, plan.tp2) == (2410.0, 2420.0)
    assert round(plan.rr1, 2) == round(8 / 3, 2)


def test_stop_fallback_to_sweep_when_ob_tiny():
    ob = Zone(2402.0, 2401.8, T("2026-07-17 12:05"))   # 0.2 + 0.5 buffer = 0.7 < 1.5
    plan = build_plan("long", ob, SWEEP, [2450.0], 1000, STD, S)
    assert plan.stop == 2389.5                           # sweep extreme 2390 - 0.5


def test_rr_measured_at_tp1():
    ob = Zone(2402.0, 2399.5, T("2026-07-17 12:05"))   # risk 3.0
    plan = build_plan("long", ob, SWEEP, [2407.7, 2450.0], 1000, STD, S)  # 1.9R at TP1
    assert isinstance(plan, Skip) and plan.reason == "rr_below_min"


def test_no_pool_skips():
    ob = Zone(2402.0, 2399.5, T("2026-07-17 12:05"))
    plan = build_plan("long", ob, SWEEP, [2401.0], 1000, STD, S)
    assert isinstance(plan, Skip) and plan.reason == "no_pool"


def test_short_plan_mirrors():
    sw = Sweep(T("2026-07-17 12:00"), "short", 2420.0, 2425.0, 5.0)
    ob = Zone(2421.0, 2418.0, T("2026-07-17 12:05"))
    plan = build_plan("short", ob, sw, [2410.0], 1000, STD, S)
    assert plan.entry == 2418.0 and plan.stop == 2421.5 and plan.tp2 is None


def test_spread_guard():
    assert spread_ok(0.9, [0.3] * 60) is True
    assert spread_ok(0.91, [0.3] * 60) is False
    assert spread_ok(5.0, []) is True


def test_limits_one_open_at_a_time():
    lim = DailyLimits(S)
    assert lim.can_enter(T("2026-07-17 12:00"), open_trades=1) == (False, "max_open")


def test_limits_two_trades_per_day():
    lim = DailyLimits(S)
    t = T("2026-07-17 12:00")
    lim.record_open(t); lim.record_close(t, 1.0)
    lim.record_open(t); lim.record_close(t, 1.0)
    assert lim.can_enter(t, 0) == (False, "max_trades")


def test_limits_two_losses_stop_day():
    lim = DailyLimits(S)
    t = T("2026-07-17 12:00")
    lim.record_open(t); lim.record_close(t, -1.0)
    assert lim.can_enter(t, 0) == (True, "")
    lim.record_open(t); lim.record_close(t, -1.0)
    assert lim.can_enter(t, 0)[0] is False


def test_limits_reset_next_day():
    lim = DailyLimits(S)
    t = T("2026-07-17 12:00")
    for _ in range(2):
        lim.record_open(t); lim.record_close(t, -1.0)
    assert lim.can_enter(T("2026-07-20 12:00"), 0) == (True, "")


# ---------- volatility-based stops ----------
def test_atr_stop_buffer_scales_with_range():
    ob = Zone(2402.0, 2390.0, T("2026-07-17 12:05"))
    plan = build_plan("long", ob, SWEEP, [2450.0], 1000, STD, S, avg_rng=10.0)
    assert plan.stop == 2390.0 - 1.5                     # 0.15 x 10


def test_atr_min_stop_falls_back_to_sweep():
    ob = Zone(2402.0, 2399.0, T("2026-07-17 12:05"))   # 3 + 1.5 buffer = 4.5 < 0.5 x 10 = 5
    plan = build_plan("long", ob, SWEEP, [2450.0], 1000, STD, S, avg_rng=10.0)
    assert plan.stop == 2390.0 - 1.5                     # sweep extreme - buffer


def test_no_range_uses_fixed_dollars():
    ob = Zone(2402.0, 2399.5, T("2026-07-17 12:05"))
    plan = build_plan("long", ob, SWEEP, [2420.0], 1000, STD, S, avg_rng=None)
    assert plan.stop == 2399.0

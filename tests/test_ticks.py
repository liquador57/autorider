import lzma

import numpy as np
import pandas as pd

import backtest.engine as eng
from backtest.ticks import decode_ticks, minute_flags, server_to_utc
from config import load
from core.risk import OrderPlan
from core.trade import TradeState

T = pd.Timestamp("2026-03-04 10:00")


def bar(o, h, l, c):
    return pd.Series({"open": o, "high": h, "low": l, "close": c})


def long_trade():
    return TradeState(OrderPlan("long", 100.0, 97.0, 103.0, None, 0.1, 1.0), T, can_split=True, close_fraction=0.0)


def test_walk_bar_order_decides_stop_or_target():
    b = bar(100.5, 103.5, 96.5, 100.0)                      # both stop (97) and target (103) inside
    lf, hf = long_trade(), long_trade()
    eng.walk_bar(lf, b, 0.3, lowfirst=True, t=T)
    eng.walk_bar(hf, b, 0.3, lowfirst=False, t=T)
    assert lf.closed and lf.realized_r() == -1.0
    assert hf.closed and hf.realized_r() == 1.0


def test_walk_bar_fill_then_target_only_if_low_came_first():
    b = bar(101.0, 104.0, 99.5, 101.0)                      # limit 100 fills, target 103 also inside
    lf, hf = long_trade(), long_trade()
    eng.walk_bar(lf, b, 0.3, lowfirst=True, t=T, pending=True)   # 101 -> 99.5 (fill) -> 104 (target)
    eng.walk_bar(hf, b, 0.3, lowfirst=False, t=T, pending=True)  # 101 -> 104 (no fill yet) -> 99.5 (fill)
    assert lf.closed and lf.realized_r() == 1.0
    assert not hf.closed


def test_short_uses_ask():
    tr = TradeState(OrderPlan("short", 100.0, 103.0, 97.0, None, 0.1, 1.0), T, can_split=True, close_fraction=0.0)
    eng.walk_bar(tr, bar(99.0, 102.8, 96.8, 99.0), 0.3, lowfirst=True, t=T)   # ask low 97.1 misses target,
    assert tr.closed and tr.realized_r() == -1.0                               # then ask high 103.1 stops
    tr2 = TradeState(tr.plan, T, can_split=True, close_fraction=0.0)
    eng.walk_bar(tr2, bar(99.0, 102.6, 96.6, 99.0), 0.3, lowfirst=False, t=T)  # high first: ask 102.9 < stop; then 96.9 <= 97
    assert tr2.closed and tr2.realized_r() == 1.0


def test_unclear_only_when_both_levels_inside(monkeypatch):
    s = load()
    calls = []
    monkeypatch.setattr("backtest.ticks.low_first", lambda *a, **k: calls.append(a) or True)
    tr = long_trade()
    assert eng._unclear_order(s, T, tr, bar(100, 102, 98, 101), 0.3) is None       # neither level
    assert eng._unclear_order(s, T, tr, bar(100, 103.5, 98, 101), 0.3) is None     # target only
    assert eng._unclear_order(s, T, tr, bar(100, 103.5, 96, 101), 0.3) is True     # both
    assert eng._unclear_order(s, T, tr, bar(100, 103.5, 99, 101), 0.3, fill=True) is True
    assert eng._unclear_order(load(BT_TICK_RESOLVE=False), T, tr, bar(100, 103.5, 96, 101), 0.3) is None
    assert len(calls) == 2


def test_minute_flags_and_time_zone():
    rec = np.array([(1_000, 0, 1005, 0, 0), (20_000, 0, 1000, 0, 0), (40_000, 0, 1010, 0, 0),     # min 0: low first
                    (61_000, 0, 1010, 0, 0), (90_000, 0, 1000, 0, 0)],                           # min 1: high first
                   dtype=[("ms", ">u4"), ("ask", ">u4"), ("bid", ">u4"), ("av", ">f4"), ("bv", ">f4")])
    assert minute_flags(decode_ticks(lzma.compress(rec.tobytes(), format=lzma.FORMAT_ALONE))) == {"0": 1, "1": 0}
    assert server_to_utc(pd.Timestamp("2026-11-19 16:00")) == pd.Timestamp("2026-11-19 14:00")   # NY winter
    assert server_to_utc(pd.Timestamp("2026-07-01 16:00")) == pd.Timestamp("2026-07-01 13:00")   # NY summer


# ------------------------------------------------------------------ slow mode
import backtest.ticks as tk  # noqa: E402


def test_turning_points_keep_extremes_only():
    assert tk.turning_points(np.array([1, 2, 3, 3, 2, 1, 4.0])).tolist() == [1, 3, 1, 4]


def test_minute_points_maps_ticks_onto_hfm_bar(monkeypatch, tmp_path):
    monkeypatch.setattr(tk, "RAW", tmp_path)
    monkeypatch.setattr(tk, "_paths", {})
    # server 16:00 (winter) = 14:00 UTC; minute 0: bid 1000 -> 1010 -> 995 -> 1002
    rec = np.array([(ms, 0, b, 0, 0) for ms, b in ((1000, 1000), (9000, 1010), (30000, 995), (50000, 1002))],
                   dtype=[("ms", ">u4"), ("ask", ">u4"), ("bid", ">u4"), ("av", ">f4"), ("bv", ">f4")])
    p = tmp_path / "2026" / "2026-11-19_14.bi5"
    p.parent.mkdir(parents=True)
    p.write_bytes(lzma.compress(rec.tobytes(), format=lzma.FORMAT_ALONE))
    pts = tk.minute_points(pd.Timestamp("2026-11-19 16:00"), 3700.0, 3703.0, 3697.0, 3699.0)
    assert pts[0] == 3700.0 and pts[-1] == 3699.0
    assert pts[2] == 3703.0 and pts[3] == 3697.0                 # high before low, levels from the HFM bar
    assert tk.minute_points(pd.Timestamp("2026-11-19 16:05"), 1, 2, 0.5, 1) is None   # no ticks that minute


def test_full_mode_off_by_default():
    assert eng._full_points(load(), T, bar(1, 2, 0, 1)) is None

import pandas as pd
from config import load
from core.levels import Levels
from core.risk import SymbolSpec
from core.setup import SetupMachine, State, PlaceLimit, CancelOrder, Log
from tests.helpers import bars, flat

S = load()
T = pd.Timestamp
LV = Levels(pdh=2420.0, pdl=2400.0, day=T("2026-07-16").date())
SPEC = SymbolSpec(100, 0.01, 1.0, 0.01, 0.01, 50, 2)
TF = {"1min": pd.Timedelta("1min"), "5min": pd.Timedelta("5min"), "15min": pd.Timedelta("15min")}

M5_ROWS = [
    (2403, 2404, 2402, 2403), (2403, 2404, 2402, 2403), (2403, 2406, 2402, 2404),
    (2404, 2405, 2401, 2402), (2402, 2403, 2400, 2401), (2401, 2402, 2398, 2400),
    (2400, 2402, 2399, 2401), (2401, 2402, 2399.5, 2400), (2400, 2405, 2400, 2404.5),
    (2404.5, 2408, 2404, 2407),
]  # 11:30 .. 12:15 ; BOS candle 12:15 closes at 12:20


def _frames(m15_hist_range=0.4, sweep_bar=(2403, 2405, 2398, 2400.5), m5_rows=M5_ROWS, m1=None):
    hist = bars([(2403, 2403 + m15_hist_range, 2403, 2403)] * 100, "2026-07-16 10:45", "15min")
    sweep = bars([sweep_bar], "2026-07-17 11:45", "15min")
    m15 = pd.concat([hist, sweep])
    m5 = bars(m5_rows, "2026-07-17 11:30", "5min")
    m1 = m1 if m1 is not None else bars([], "2026-07-17 11:30", "1min")
    return {"15min": m15, "5min": m5, "1min": m1}


def _closed(frames, t):
    return {k: f[f.index + TF[k] <= t] for k, f in frames.items()}


def feed(machine, frames, times):
    out = []
    for t in times:
        out += machine.on_bar(T(t), _closed(frames, T(t)), 1000.0, SPEC, 0.3, [0.3] * 60)
    return out


def _times(start, end, freq="5min"):
    return [str(x) for x in pd.date_range(start, end, freq=freq)]


def test_full_long_sequence_places_limit():
    m = SetupMachine("long", LV, S)
    acts = feed(m, _frames(m15_hist_range=6.0), _times("2026-07-17 12:00", "2026-07-17 12:20"))
    places = [a for a in acts if isinstance(a, PlaceLimit)]
    assert len(places) == 1
    p = places[0].plan
    # avg 15M range = 6.0 -> buffer 0.15 x 6 = 0.90 below the OB low of 2399.5
    assert p.direction == "long" and p.entry == 2402.0 and abs(p.stop - 2398.6) < 1e-9 and p.tp1 == 2420.0
    assert m.state == State.ORDER_PLACED


def test_fast_regime_uses_1min_frame():
    m = SetupMachine("long", LV, S)
    feed(m, _frames(m15_hist_range=0.4, sweep_bar=(2403, 2405, 2398, 2400.5)), ["2026-07-17 12:00"])
    assert m.state == State.WAIT_BOS and m.tf == "1min"      # 7.0 range vs 0.4 avg


def test_normal_regime_uses_5min_frame():
    m = SetupMachine("long", LV, S)
    feed(m, _frames(m15_hist_range=6.0), ["2026-07-17 12:00"])
    assert m.state == State.WAIT_BOS and m.tf == "5min"


def test_outside_window_no_action():
    m = SetupMachine("long", LV, S)
    fr = _frames()
    fr["15min"].index = fr["15min"].index - pd.Timedelta(hours=3)   # sweep closes 09:00 server = 14:00 KL
    acts = feed(m, fr, ["2026-07-17 09:00"])
    assert m.state == State.WAIT_SWEEP and not any(isinstance(a, PlaceLimit) for a in acts)


def _placed_machine(m1=None, extra_m5=0):
    rows = M5_ROWS + [(2410, 2411, 2409, 2410)] * extra_m5
    fr = _frames(m15_hist_range=6.0, m5_rows=rows, m1=m1)
    m = SetupMachine("long", LV, S)
    feed(m, fr, _times("2026-07-17 12:00", "2026-07-17 12:20"))
    assert m.state == State.ORDER_PLACED
    return m, fr


def test_unfilled_cancel_after_12_bars():
    m, fr = _placed_machine(extra_m5=12)
    acts = feed(m, fr, _times("2026-07-17 12:25", "2026-07-17 13:20"))
    cancels = [a for a in acts if isinstance(a, CancelOrder)]
    assert [c.reason for c in cancels] == ["expired"]
    assert m.state == State.WAIT_SWEEP


def test_cancel_when_tp1_touched_first():
    m1 = bars([(2410, 2420.5, 2409, 2415)], "2026-07-17 12:20", "1min")
    m, fr = _placed_machine(m1=m1)
    acts = feed(m, fr, ["2026-07-17 12:21"])
    assert [a.reason for a in acts if isinstance(a, CancelOrder)] == ["tp1_first"]


def test_expired_setup_rearms():
    rows = M5_ROWS[:6] + [(2401, 2402, 2400.5, 2401)] * 21
    fr = _frames(m15_hist_range=6.0, m5_rows=rows)
    m = SetupMachine("long", LV, S)
    acts = feed(m, fr, _times("2026-07-17 12:00", "2026-07-17 13:45"))
    assert any(isinstance(a, Log) and "setup_expired" in a.msg for a in acts)
    assert m.state == State.WAIT_SWEEP


def test_notify_filled_and_closed():
    m, _ = _placed_machine()
    m.notify_filled()
    assert m.state == State.IN_TRADE
    m.notify_closed()
    assert m.state == State.WAIT_SWEEP


def test_wants_bar_matches_old_gating():
    m = SetupMachine("long", LV, S)
    assert m.wants_bar(T("2026-07-17 12:15"), busy=False)
    assert not m.wants_bar(T("2026-07-17 12:16"), busy=False)      # WAIT_SWEEP off 15-minute
    assert not m.wants_bar(T("2026-07-17 12:15"), busy=True)       # WAIT_SWEEP while busy
    m.state, m.tf = State.WAIT_BOS, "5min"
    assert not m.wants_bar(T("2026-07-17 12:16"), busy=False)
    assert m.wants_bar(T("2026-07-17 12:20"), busy=True)
    m.tf = "1min"
    assert m.wants_bar(T("2026-07-17 12:16"), busy=False)
    m.state = State.IN_TRADE
    assert not m.wants_bar(T("2026-07-17 12:20"), busy=False)

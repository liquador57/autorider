"""Dashboard setup panel: step-by-step status for SNR1 and zone bounce."""
import pandas as pd

from config import load
from core.snr1_structure import SRZone
import dashboard.setup_status as ss
from dashboard.setup_status import snr1_status, zb_status

S = load(STRATEGY="snr1.1")
T0 = pd.Timestamp("2026-11-20 07:00")


def m5_frame(rows, start=T0):
    idx = pd.date_range(start, periods=len(rows), freq="5min")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx, dtype=float)


# uptrend line from bar 0 (3500) to bar 40 (3540): +1.0 per bar. Bars sit $3 above it,
# bar 45 closes below (break), bar 47 rallies back to the line (pullback), bars after are quiet.
def line_at(i):
    return 3500.0 + i


ROWS = [(line_at(i) + 3, line_at(i) + 4, line_at(i) + 2, line_at(i) + 3.5) for i in range(45)]
ROWS += [(line_at(45) + 2, line_at(45) + 2.5, line_at(45) - 4, line_at(45) - 3)]            # 45 break
ROWS += [(line_at(46) - 3, line_at(46) - 2, line_at(46) - 5, line_at(46) - 4)]              # 46
ROWS += [(line_at(47) - 4, line_at(47) - 0.5, line_at(47) - 5, line_at(47) - 2)]            # 47 pullback
ROWS += [(line_at(48) - 2, line_at(48) - 1.5, line_at(48) - 3, line_at(48) - 2.5)]          # 48
M5 = m5_frame(ROWS)
LINE = {"side": "short", "t0": str(T0), "p0": 3500.0, "t1": str(T0 + 40 * pd.Timedelta("5min")), "p1": 3540.0}


def ev_start():
    return {"ts": "2026-11-20T13:00:00", "type": "start", "strategy": "snr1.1"}


def ev_status(both="watch", zb="watch", line=None):
    e = {"ts": "2026-11-20T13:00:01", "type": "status", "machines": {"both": both, "zb": zb}}
    if line:
        e["line"] = line
    return e


def steps(res, state=None):
    return [st for st in res["steps"] if state is None or st["state"] == state]


def text(res):
    return " | ".join(f"{st['label']} {st['detail']}" for st in res["steps"])


def test_snr1_broken_shows_break_pullback_and_waiting_engulfing():
    events = [ev_start(), ev_status("broken", line=LINE),
              {"ts": "2026-11-20T16:50:00", "type": "log", "dir": "both",
               "msg": "trendline break (uptrend) at 3542.00, line 3545.00 -> watch for short"}]
    res = snr1_status(M5, S, events)
    assert res["state"] == "broken"
    labels = {st["label"]: st["state"] for st in res["steps"]}
    assert labels["Break"] == "done"
    assert labels["Pullback to line"] == "done"
    assert labels["Bearish engulfing"] == "wait"
    left = S.SNR1_PULLBACK_BARS - 3                       # bars 46, 47, 48 closed after the break
    assert f"{left} candles left" in text(res)


def test_snr1_ignores_events_before_last_start():
    events = [ev_start(), ev_status("broken", line=LINE), ev_start(), ev_status("watch")]
    assert snr1_status(M5, S, events)["state"] == "watch"


def test_snr1_in_trade_shows_filled_levels():
    events = [ev_start(), ev_status("in_trade"),
              {"ts": "2026-11-20T12:55:06", "type": "filled", "slot": "both", "direction": "long",
               "entry": 3533.93, "stop": 3520.5, "tp1": 3556.36, "tp2": 3619.9, "lots": 0.02}]
    res = snr1_status(M5, S, events)
    assert "3533.93" in text(res) and "3520.50" in text(res)


def test_zb_downtrend_only_shorts_and_no_zone_above_blocks(monkeypatch):
    monkeypatch.setattr(ss, "sr_zones", lambda *a, **k: [SRZone(top=3500.0, bottom=3495.0, touches=3)])
    d1 = m5_frame([(c, c, c, c) for c in [4000.0 - 5 * i for i in range(80)]], start="2026-08-01")
    res = zb_status(M5, d1, S, [ev_start(), ev_status()], price=3560.0)
    assert "shorts only" in text(res)
    assert any("no 3+ zone above price" in st["detail"] for st in steps(res, "block"))


def test_zb_no_d1_data():
    d1 = m5_frame([(1.0, 1.0, 1.0, 1.0)] * 5, start="2026-11-01")
    res = zb_status(M5, d1, S, [ev_start(), ev_status()], price=3560.0)
    assert any("no data" in st["detail"] for st in steps(res, "block"))


def test_snr1_break_without_journal_line_uses_the_latest_cross():
    # no break log: fall back to the latest fresh cross (bar 50), like a re-armed bot would
    rows = ROWS + [(line_at(49) - 1, line_at(49) + 3, line_at(49) - 1, line_at(49) + 2),
                   (line_at(50) + 2, line_at(50) + 2, line_at(50) - 4, line_at(50) - 3)]
    events = [ev_start(), ev_status("broken", line=LINE)]
    res = snr1_status(m5_frame(rows), S, events)
    brk = next(st for st in res["steps"] if st["label"] == "Break")
    assert brk["detail"].startswith("17:15 KL")       # bar 50 = 11:10 server, closes 11:15 = 17:15 KL
    assert f"{S.SNR1_PULLBACK_BARS} candles left" in text(res)


# ---------------------------------------------------------------- review fixes
def test_snr1_break_comes_from_the_bots_journal_line():
    # the bot logged its break at bar 50's close (11:15 server = 17:15 KL), not the earlier cross at bar 45
    rows = ROWS + [(line_at(49) - 1, line_at(49) + 3, line_at(49) - 1, line_at(49) + 2),
                   (line_at(50) + 2, line_at(50) + 2, line_at(50) - 4, line_at(50) - 3)]
    events = [ev_start(), {"ts": "2026-11-20T17:15:02", "type": "log", "dir": "both",
                           "msg": "trendline break (uptrend) at 3547.00, line 3550.00 -> watch for short"},
              ev_status("broken", line=LINE)]
    brk = next(st for st in snr1_status(m5_frame(rows), S, events)["steps"] if st["label"] == "Break")
    assert brk["detail"].startswith("17:15 KL")


def test_zb_loss_cap_uses_the_broker_day():
    d1 = m5_frame([(c, c, c, c) for c in [4000.0 - 5 * i for i in range(80)]], start="2026-08-01")
    loss = {"ts": "2026-11-19T23:00:00", "type": "closed", "slot": "both", "r": -1.0}   # 17:00 server, 19th
    late = m5_frame([(3500.0, 3501.0, 3499.0, 3500.0)] * 30, start="2026-11-19 16:30")  # last bar 18:55 server
    res = zb_status(late, d1, S, [ev_start(), ev_status(), loss], price=3560.0)
    assert any(st["label"] == "Loss cap" and st["state"] == "block" for st in res["steps"])
    nextday = m5_frame([(3500.0, 3501.0, 3499.0, 3500.0)] * 30, start="2026-11-20 00:30")  # new server day
    res = zb_status(nextday, d1, S, [ev_start(), ev_status(), loss], price=3560.0)
    assert any(st["label"] == "Loss cap" and st["state"] == "done" for st in res["steps"])


def test_adopted_trade_after_restart_is_shown():
    filled = {"ts": "2026-11-20T12:55:06", "type": "filled", "slot": "both", "ticket": 777, "direction": "long",
              "entry": 3533.93, "stop": 3520.5, "tp1": 3556.36, "tp2": None, "lots": 0.02}
    events = [ev_start(), filled, ev_start(),
              {"ts": "2026-11-20T13:30:00", "type": "recover", "msg": "adopted open position 777 (slot both); ..."},
              {"ts": "2026-11-20T13:30:01", "type": "status", "machines": {"both": "watch", "zb": "watch"},
               "in_trade": True}]
    res = snr1_status(M5, S, events)
    assert "3533.93" in text(res)


def test_break_log_a_second_early_still_matches_its_bar():
    # PC clock a little behind the broker: bar 45 closes 16:50 KL but the log says 16:49:59
    events = [ev_start(), {"ts": "2026-11-20T16:49:59", "type": "log", "dir": "both",
                           "msg": "trendline break (uptrend) at 3542.00, line 3545.00 -> watch for short"},
              ev_status("broken", line=LINE)]
    brk = next(st for st in snr1_status(M5, S, events)["steps"] if st["label"] == "Break")
    assert brk["detail"].startswith("16:50 KL")

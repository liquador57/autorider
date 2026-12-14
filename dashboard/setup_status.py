"""Step-by-step status of each SNR1.1 part for the dashboard's ☰ panel.

Recomputed from closed MT5 bars + the journal with the bot's own detectors and settings,
so the bot itself never changes. Times are shown in Kuala Lumpur time.
Each result: {"state", "title", "steps": [{"label", "state": done|wait|info|block, "detail"}]}.
"""
import pandas as pd

from core.clock import KL, NY, SERVER_MINUS_NY, server_to_kl
from core.snr1 import atr
from core.snr1_structure import Trendline, line_value, sr_zones, trend_and_line


def _step(label, state, detail="") -> dict:
    return {"label": label, "state": state, "detail": detail}


def _kl(t) -> str:
    return server_to_kl(pd.Timestamp(t)).strftime("%H:%M")


def _kl_to_server(ts) -> pd.Timestamp:
    """Journal timestamps are local Kuala Lumpur time; bars are broker server time."""
    return pd.Timestamp(ts).tz_localize(KL).tz_convert(NY).tz_localize(None) + SERVER_MINUS_NY


def _open_trade(events: list[dict], slot: str) -> dict | None:
    """The slot's open trade from the whole journal: filled (or adopted after a restart), not yet closed."""
    open_, by_ticket = {}, {}
    for e in events:
        typ = e.get("type")
        if typ == "filled":
            by_ticket[e.get("ticket")] = e
            open_[e.get("slot")] = e
        elif typ == "recover" and str(e.get("msg", "")).startswith("adopted open position"):
            parts = e["msg"].split()
            ticket = int(parts[3]) if parts[3].isdigit() else None
            sl = e["msg"].split("(slot ", 1)[1].split(")", 1)[0] if "(slot " in e["msg"] else None
            if ticket in by_ticket:
                open_[sl] = by_ticket[ticket]
        elif typ == "closed":
            open_.pop(e.get("slot"), None)
    return open_.get(slot)


def _since_start(events: list[dict]) -> list[dict]:
    """Only what the current bot run said: events after the last 'start'."""
    i = max((k for k, e in enumerate(events) if e.get("type") == "start"), default=-1)
    return events[i + 1:]


def _last(events, typ, **match):
    return next((e for e in reversed(events) if e.get("type") == typ
                 and all(e.get(k) == v for k, v in match.items())), None)


def _machine_state(events, key) -> tuple[str, dict]:
    st = _last(events, "status") or {}
    return st.get("machines", {}).get(key, "watch"), st


def _trade_steps(events, slot) -> list[dict]:
    f = _open_trade(events, slot) or _last(events, "placed", slot=slot)
    if f is None:
        return [_step("Trade", "info", "order sent, waiting for the fill")]
    tp2 = f" · TP2 {f['tp2']:.2f}" if f.get("tp2") else ""
    return [_step("Trade", "done", f"{f['direction']} {f.get('lots', '')} lots @ {f['entry']:.2f}"),
            _step("Levels", "info", f"SL {f['stop']:.2f} · TP1 {f['tp1']:.2f}{tp2}")]


# ---------------------------------------------------------------- SNR1
def snr1_status(m5: pd.DataFrame, s, events: list[dict]) -> dict:
    ev = _since_start(events)
    state, st = _machine_state(ev, "both")
    if state == "watch" and st.get("in_trade") and _open_trade(events, "both"):
        state = "in_trade"                         # adopted after a restart: slot busy, machine still 'watch'
    if state in ("placed", "in_trade"):
        return {"state": state, "title": "SNR1 · in a trade" if state == "in_trade" else "SNR1 · order sent",
                "steps": _trade_steps(events, "both")}
    if len(m5) < 2:
        return {"state": state, "title": "SNR1 · no data", "steps": [_step("Data", "block", "no 5M bars")]}
    if state == "broken" and st.get("line"):
        return _snr1_broken(m5, s, st["line"], ev)
    return _snr1_watch(m5, s, state)


def _snr1_watch(m5, s, state) -> dict:
    now = m5.index[-1]
    trend, line = trend_and_line(m5, now, s.SNR1_LOOKBACK, s.SNR1_SWING_N)
    if line is None:
        return {"state": state, "title": "SNR1 · watching",
                "steps": [_step("Trend", "info", "no clear trend: no trendline to break")]}
    lv = line_value(line, m5, now)
    side, word = ("short", "below") if trend == "up" else ("long", "above")
    return {"state": state, "title": f"SNR1 · watching ({trend}trend)", "steps": [
        _step("Trend", "done", f"{trend}trend · line {line.p0:.2f} → {line.p1:.2f}"),
        _step("Break", "wait", f"5M close {word} the line (≈{lv:.2f} now) → watch for {side}"),
        _step("Then", "info", "pullback to the line + engulfing candle")]}


def _snr1_broken(m5, s, ln, events) -> dict:
    line = Trendline(pd.Timestamp(ln["t0"]), float(ln["p0"]), pd.Timestamp(ln["t1"]), float(ln["p1"]))
    short = ln["side"] == "short"
    steps = [_step("Line", "done", f"{'up' if short else 'down'}trend line {line.p0:.2f} → {line.p1:.2f}")]
    # the break bar: the bar the bot logged its break on; else the latest fresh close across the line
    brk = None
    log = _last(events, "log", dir="both")
    if log and str(log.get("msg", "")).startswith("trendline break") and log.get("ts"):
        # the bar whose close is nearest the log time (PC and broker clocks differ by a few seconds)
        closes = m5.index + pd.Timedelta("5min")
        gap = abs(closes - _kl_to_server(log["ts"]))
        k = int(gap.argmin()) if len(m5) else -1
        if k >= 0 and gap[k] <= pd.Timedelta("150s") and m5.index[k] > line.t1:
            brk = m5.index[k]
    after = m5[m5.index > line.t1] if brk is None else m5.iloc[0:0]
    for t in after.index:
        i = m5.index.get_loc(t)
        lv, lv_prev = line_value(line, m5, t), line_value(line, m5, m5.index[i - 1])
        c, pc = m5["close"].iloc[i], m5["close"].iloc[i - 1]
        if lv is not None and lv_prev is not None and \
                ((c < lv and pc >= lv_prev) if short else (c > lv and pc <= lv_prev)):
            brk = t
    title = f"SNR1 · {ln['side']} setup · waiting"
    if brk is None:
        steps.append(_step("Break", "done", "break seen by the bot (bar not in the chart window)"))
        return {"state": "broken", "title": title, "steps": steps}
    steps.append(_step("Break", "done", f"{_kl(brk + pd.Timedelta('5min'))} KL · close "
                                        f"{m5.loc[brk, 'close']:.2f}"))
    post = m5[m5.index > brk]
    now = m5.index[-1]
    lv_now = line_value(line, m5, now)
    tol = s.SNR1_PULLBACK_TOL
    touched = bool(len(post)) and lv_now is not None and any(
        (post.loc[t, "high"] >= line_value(line, m5, t) - tol) if short else
        (post.loc[t, "low"] <= line_value(line, m5, t) + tol) for t in post.index)
    steps.append(_step("Pullback to line", "done" if touched else "wait",
                       f"line ≈{lv_now:.2f} now" + ("" if touched else f" · needs price within ${tol:.2f}")))
    steps.append(_step("Bearish engulfing" if short else "Bullish engulfing", "wait" if touched else "info",
                       "red body covers the previous green body" if short
                       else "green body covers the previous red body"))
    left = s.SNR1_PULLBACK_BARS - len(post)
    end = server_to_kl(brk + (s.SNR1_PULLBACK_BARS + 1) * pd.Timedelta("5min"))
    steps.append(_step("Expires", "info", f"{max(left, 0)} candles left (≈{end:%H:%M} KL)"))
    steps.append(_preview(m5, s, short, post))
    return {"state": "broken", "title": title, "steps": steps}


def _preview(m5, s, short, post) -> dict:
    if not len(post):
        return _step("If it fires now", "info", "no candles since the break yet")
    entry = float(m5["close"].iloc[-1])
    buf = s.SNR1_STOP_BUFFER_ATR * atr(m5, 14) if s.SNR1_STOP_BUFFER_ATR > 0 else s.SNR1_STOP_BUFFER
    stop = float(post["high"].max()) + buf if short else float(post["low"].min()) - buf
    zones = sr_zones(m5, m5.index[-1], s.SNR1_LOOKBACK, s.SNR1_SWING_N, s.SNR1_ZONE_WIDTH, s.SNR1_MIN_TOUCHES)
    tps = sorted((z.top for z in zones if z.top < entry), reverse=True) if short \
        else sorted(z.bottom for z in zones if z.bottom > entry)
    if not tps:
        return _step("If it fires now", "block", f"stop ≈{stop:.2f} · no S/R zone for TP1 → skipped")
    rr = abs(entry - tps[0]) / abs(stop - entry) if stop != entry else 0.0
    ok = rr >= s.SNR1_MIN_RR - 1e-9
    return _step("If it fires now", "info" if ok else "block",
                 f"entry ≈{entry:.2f} · stop ≈{stop:.2f} · TP1 {tps[0]:.2f} ({rr:.1f}R)"
                 + ("" if ok else f" → under {s.SNR1_MIN_RR}R, skipped"))


# ---------------------------------------------------------------- zone bounce
def zb_status(m5: pd.DataFrame, d1: pd.DataFrame, s, events: list[dict], price: float) -> dict:
    ev = _since_start(events)
    state, st = _machine_state(ev, "zb")
    if state == "watch" and st.get("in_trade") and _open_trade(events, "zb"):
        state = "in_trade"
    if state in ("placed", "in_trade"):
        return {"state": state, "title": "Zone bounce · in a trade" if state == "in_trade"
                else "Zone bounce · order sent", "steps": _trade_steps(events, "zb")}
    steps = []
    n = s.ZB_TREND_EMA
    sides = ["long", "short"]
    if n <= 0:
        steps.append(_step("D1 trend", "info", "filter off: both sides"))
    elif d1 is None or len(d1) < n:
        steps.append(_step("D1 trend", "block", "no data: the bot won't trade"))
        sides = []
    else:
        c, e = float(d1["close"].iloc[-1]), float(d1["close"].ewm(span=n, adjust=False).mean().iloc[-1])
        up = c > e
        sides = ["long"] if up else ["short"]
        steps.append(_step("D1 trend", "done", f"{'UP' if up else 'DOWN'} ({c:.2f} {'>' if up else '<'} "
                                               f"EMA{n} {e:.2f}) → {'longs' if up else 'shorts'} only"))
    # loss cap: losses on the current broker (server) day, any part, like the bot's DailyLimits
    day = (m5.index[-1] + pd.Timedelta("5min")).normalize() if len(m5) else None
    losses = sum(1 for x in events if x.get("type") == "closed" and float(x.get("r", 0)) < 0
                 and x.get("ts") and _kl_to_server(x["ts"]).normalize() == day)
    if losses >= s.ZB_MAX_LOSSES_PER_DAY:
        steps.append(_step("Loss cap", "block", f"{losses} loss today → done for the day"))
        sides = []
    else:
        steps.append(_step("Loss cap", "done", f"{losses} / {s.ZB_MAX_LOSSES_PER_DAY} losses today"))
    if not len(m5):
        steps.append(_step("Zones", "block", "no 5M bars"))
        return {"state": state, "title": "Zone bounce · no data", "steps": steps}
    zones = sr_zones(m5, m5.index[-1], s.SNR1_LOOKBACK, s.SNR1_SWING_N, s.SNR1_ZONE_WIDTH, s.ZB_MIN_TOUCHES)
    if "short" in sides:
        above = sorted((z for z in zones if z.bottom > price), key=lambda z: z.bottom)
        steps.append(_step("Resistance zone", "done" if above else "block",
                           f"{above[0].bottom:.2f}–{above[0].top:.2f} ({above[0].touches}x)" if above
                           else f"no 3+ zone above price ({price:.2f})"))
        if above:
            steps.append(_step("Bearish engulfing", "wait", f"price reaches {above[0].bottom:.2f}, "
                                                            "red candle engulfs and closes below it"))
    if "long" in sides:
        below = sorted((z for z in zones if z.top < price), key=lambda z: -z.top)
        steps.append(_step("Support zone", "done" if below else "block",
                           f"{below[0].bottom:.2f}–{below[0].top:.2f} ({below[0].touches}x)" if below
                           else f"no 3+ zone below price ({price:.2f})"))
        if below:
            steps.append(_step("Bullish engulfing", "wait", f"price dips to {below[0].top:.2f}, "
                                                            "green candle engulfs and closes above it"))
    can = any(st["state"] == "wait" for st in steps)
    return {"state": state, "title": "Zone bounce · " + ("waiting for a bounce" if can else "can't trade now"),
            "steps": steps}

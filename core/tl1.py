"""TL1: trendline-following (continuation) setup. Fork of SNR1, opposite idea.

SNR1 trades the trendline BREAK (reversal). TL1 trades the trendline BOUNCE (with the trend):
uptrend -> price pulls back to the rising line, holds it -> bullish engulfing -> long.
Downtrend is the mirror (short off the falling line).

watch   -> a 5M bar tags the line (within tol) and closes on the trend side -> touched
touched -> engulfing in trend direction -> market order                      -> placed
           close through the line -> cancel; no signal in N bars -> cancel
placed -> filled -> in_trade -> closed -> watch
Feed once per closed 1-minute bar; acts only when a 5M bar has just closed.

TL1_ENTRY = "limit" (2026-11-23 fix, docs/superpowers/specs/2026-11-23-tl1-limit-design.md):
after every 5M close, (re)place a limit order ON the trendline (its value at the next bar), in the
trend direction. Stop = max(TL1_STOP_ATR x ATR14, TL1_MIN_STOP) beyond the entry; target = TL1_TP_RR R,
optional breakeven at TL1_BE_AT_R. A close through the line kills that line until a new one forms.
"""
from enum import Enum

import pandas as pd

from core.risk import OrderPlan, Skip, SymbolSpec, size_lots
from core.setup import CancelOrder, Log, PlaceLimit
from core.snr1_structure import (is_bearish_engulfing, is_bullish_engulfing, line_value, sr_zones,
                                 trend_and_line)

M5 = pd.Timedelta("5min")


def atr14(df: pd.DataFrame, n: int = 14) -> float:
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return float(tr.iloc[-n:].mean())


def line_now(df: pd.DataFrame, lookback: int, swing_n: int):
    """(trend, line, value at last closed bar, value at the next bar) or None. Pure; shared with the fast sim."""
    trend, line = trend_and_line(df, df.index[-1], lookback, swing_n)
    if line is None:
        return None
    i0, i1 = df.index.get_indexer([line.t0, line.t1])
    if min(i0, i1) < 0 or i1 == i0:
        return None
    slope = (line.p1 - line.p0) / (i1 - i0)
    n = len(df) - 1
    return trend, line, line.p0 + slope * (n - i0), line.p0 + slope * (n + 1 - i0)


def in_hours(hour: int, windows) -> bool:
    """windows = ((start, end), ...) server hours, end exclusive, may wrap midnight; () = always."""
    if not windows:
        return True
    return any((a <= hour < b) if a < b else (hour >= a or hour < b) for a, b in windows)


class TL1State(Enum):
    WATCH = "watch"
    TOUCHED = "touched"
    PLACED = "placed"
    IN_TRADE = "in_trade"


class TL1Machine:
    direction = "both"

    def __init__(self, s):
        self.s = s
        self.skips: list[Skip] = []
        self.dead_line = None        # limit mode: line a close went through; ignored until a new one forms
        self.rearm()

    # ------------------------------------------------------------ lifecycle
    def rearm(self, why: str = "") -> list:
        self.state = TL1State.WATCH
        self.side = self.line = self.touch_time = None
        self.extreme = None          # pullback low (long) / high (short) since the touch
        return [Log(f"rearm: {why}")] if why else []

    def _skip(self, reason: str, t) -> list:
        self.skips.append(Skip(reason, t))
        return [Log(f"skip: {reason}")] + self.rearm(reason)

    def wants_bar(self, t, busy: bool) -> bool:
        if pd.Timestamp(t).minute % 5:
            return False
        if self.s.TL1_ENTRY == "limit":      # its own pending order is moved every bar
            return self.state != TL1State.IN_TRADE
        return not busy and self.state != TL1State.IN_TRADE

    def notify_filled(self):
        self.state = TL1State.IN_TRADE

    def notify_closed(self):
        self.rearm()

    # ------------------------------------------------------------ main
    def on_bar(self, t, frames: dict, balance: float, spec: SymbolSpec, spread_now: float, spread_recent) -> list:
        df = frames["5min"]
        if len(df) < 2 or df.index[-1] + M5 != pd.Timestamp(t):
            return []
        t = pd.Timestamp(t)
        if self.s.TL1_ENTRY == "limit":
            return self._limit(t, df, balance, spec)
        if self.state == TL1State.WATCH:
            return self._watch(t, df, balance, spec)
        if self.state == TL1State.TOUCHED:
            return self._touched(t, df, balance, spec)
        return []

    def _watch(self, t, df, balance, spec) -> list:
        s = self.s
        trend, line = trend_and_line(df.iloc[:-1], df.index[-2], s.TL1_LOOKBACK, s.TL1_SWING_N)
        if line is None:
            return []
        bar = df.iloc[-1]
        lv = line_value(line, df, df.index[-1])
        if lv is None:
            return []
        if trend == "up" and bar["low"] <= lv + s.TL1_TOUCH_TOL and bar["close"] >= lv:
            side = "long"
        elif trend == "down" and bar["high"] >= lv - s.TL1_TOUCH_TOL and bar["close"] <= lv:
            side = "short"
        else:
            return []
        self.state, self.side, self.line, self.touch_time = TL1State.TOUCHED, side, line, df.index[-1]
        log = Log(f"trendline touch ({trend}trend) at {bar['close']:.2f}, line {lv:.2f} -> watch for {side}")
        return [log] + self._touched(t, df, balance, spec)      # the touch bar itself may be the signal

    def _touched(self, t, df, balance, spec) -> list:
        s, long = self.s, self.side == "long"
        bar, prev, bt = df.iloc[-1], df.iloc[-2], df.index[-1]
        lv = line_value(self.line, df, bt)
        if lv is None:
            return self.rearm("line_lost")
        if (bar["close"] < lv) if long else (bar["close"] > lv):
            return self.rearm("line_broken")
        self.extreme = (min(self.extreme, bar["low"]) if long else max(self.extreme, bar["high"])) \
            if self.extreme is not None else (bar["low"] if long else bar["high"])
        engulf = is_bullish_engulfing(prev, bar) if long else is_bearish_engulfing(prev, bar)
        if engulf:
            return self._plan(t, df, bar, balance, spec)
        if (df.index >= self.touch_time).sum() >= s.TL1_SIGNAL_BARS:
            return self.rearm("no_signal")
        return []

    def _plan(self, t, df, bar, balance, spec) -> list:
        s, long = self.s, self.side == "long"
        entry = float(bar["close"])
        stop = self.extreme - s.TL1_STOP_BUFFER if long else self.extreme + s.TL1_STOP_BUFFER
        risk = abs(stop - entry)
        zones = sr_zones(df, df.index[-1], s.TL1_LOOKBACK, s.TL1_SWING_N, s.TL1_ZONE_WIDTH, s.TL1_MIN_TOUCHES)
        if long:
            targets = sorted(z.bottom for z in zones if z.bottom > entry)
        else:
            targets = sorted((z.top for z in zones if z.top < entry), reverse=True)
        if not targets:
            if s.TL1_NO_ZONE_RR <= 0:
                return self._skip("no_zone", t)
            targets = [entry + s.TL1_NO_ZONE_RR * risk if long else entry - s.TL1_NO_ZONE_RR * risk]
        tp1, tp2 = targets[0], (targets[1] if len(targets) > 1 else None)
        rr1 = abs(entry - tp1) / risk
        if rr1 < s.TL1_MIN_RR - 1e-9:
            return self._skip("rr_below_min", t)
        lots = size_lots(balance, entry, stop, spec, s.RISK_PCT)
        if lots <= 0:
            return self._skip("min_lot_exceeds_risk", t)
        plan = OrderPlan(self.side, entry, stop, tp1, tp2, lots, rr1, fast=False, market=True)
        self.state = TL1State.PLACED
        return [Log(f"engulfing at {entry:.2f}: {self.side} stop {stop:.2f} tp1 {tp1:.2f}"), PlaceLimit(plan)]

    # ------------------------------------------------------------ limit-at-line mode
    def _limit(self, t, df, balance, spec) -> list:
        s, out = self.s, []
        if self.state == TL1State.PLACED:
            out.append(CancelOrder("move"))
            self.state = TL1State.WATCH
        now = line_now(df, s.TL1_LOOKBACK, s.TL1_SWING_N)
        if now is None:
            return out
        trend, line, lv, lv_next = now
        close = float(df["close"].iloc[-1])
        if (trend == "up" and close < lv) or (trend == "down" and close > lv):
            self.dead_line = line
            return out
        if line == self.dead_line or not in_hours(t.hour, s.TL1_HOURS):
            return out
        long = trend == "up"
        sign = 1 if long else -1
        a = atr14(df)
        level = lv_next + sign * (s.TL1_LIMIT_OFFSET + s.TL1_LIMIT_OFFSET_ATR * a)   # offset: trend side of the line
        if (close <= level) if long else (close >= level):       # limit would be on the wrong side of price
            return out
        dist = max(s.TL1_STOP_ATR * a, s.TL1_MIN_STOP)
        entry = round(level, 2)
        stop = entry - sign * dist
        if s.TL1_BE_AT_R > 0:
            tp1, tp2 = entry + sign * s.TL1_BE_AT_R * dist, entry + sign * s.TL1_TP_RR * dist
        else:
            tp1, tp2 = entry + sign * s.TL1_TP_RR * dist, None
        lots = size_lots(balance, entry, stop, spec, s.RISK_PCT)
        if lots <= 0:
            self.skips.append(Skip("min_lot_exceeds_risk", t))
            return out
        self.state, self.side, self.line = TL1State.PLACED, ("long" if long else "short"), line
        plan = OrderPlan(self.side, entry, stop, tp1, tp2, lots, s.TL1_TP_RR)
        return out + [PlaceLimit(plan)]

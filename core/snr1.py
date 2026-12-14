"""SNR1 as a state machine (one machine handles both directions, runs 24/5).

watch  -> a 5M close crosses the trendline of the current trend          -> broken
broken -> pullback to the line + engulfing -> market order               -> placed
placed -> filled -> in_trade -> closed -> watch
Cancel back to watch if price closes back across the line or no signal in N bars.
Feed once per closed 1-minute bar; acts only when a 5M bar has just closed.
"""
from enum import Enum

import pandas as pd

from core.risk import OrderPlan, Skip, SymbolSpec, size_lots
from core.setup import Log, PlaceLimit
from core.snr1_structure import (is_bearish_engulfing, is_bullish_engulfing, line_value, sr_zones,
                                 trend_and_line)

M5 = pd.Timedelta("5min")


def atr(df: pd.DataFrame, n: int = 14) -> float:
    """Simple average true range of the last n bars."""
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return float(tr.iloc[-n:].mean())


class SNR1State(Enum):
    WATCH = "watch"
    BROKEN = "broken"
    PLACED = "placed"
    IN_TRADE = "in_trade"


class SNR1Machine:
    direction = "both"

    def __init__(self, s):
        self.s = s
        self.skips: list[Skip] = []
        self.rearm()

    # ------------------------------------------------------------ lifecycle
    def rearm(self, why: str = "") -> list:
        self.state = SNR1State.WATCH
        self.side = self.line = self.break_time = None
        self.extreme = None          # pullback high (short) / low (long), bars after the break
        self.touched = False
        return [Log(f"rearm: {why}")] if why else []

    def _skip(self, reason: str, t) -> list:
        self.skips.append(Skip(reason, t))
        return [Log(f"skip: {reason}")] + self.rearm(reason)

    def wants_bar(self, t, busy: bool) -> bool:
        return pd.Timestamp(t).minute % 5 == 0 and not busy and self.state != SNR1State.IN_TRADE

    def notify_filled(self):
        self.state = SNR1State.IN_TRADE

    def notify_closed(self):
        self.rearm()

    # ------------------------------------------------------------ main
    def on_bar(self, t, frames: dict, balance: float, spec: SymbolSpec, spread_now: float, spread_recent) -> list:
        df = frames["5min"]
        if len(df) < 2 or df.index[-1] + M5 != pd.Timestamp(t):
            return []
        if self.state == SNR1State.WATCH:
            return self._watch(df)
        if self.state == SNR1State.BROKEN:
            return self._broken(pd.Timestamp(t), df, balance, spec)
        return []

    def _watch(self, df) -> list:
        s = self.s
        trend, line = trend_and_line(df.iloc[:-1], df.index[-2], s.SNR1_LOOKBACK, s.SNR1_SWING_N)
        if line is None:
            return []
        bar, prev = df.iloc[-1], df.iloc[-2]
        lv, lv_prev = line_value(line, df, df.index[-1]), line_value(line, df, df.index[-2])
        if lv is None or lv_prev is None:
            return []
        if trend == "up" and bar["close"] < lv and prev["close"] >= lv_prev:      # fresh cross only
            side = "short"
        elif trend == "down" and bar["close"] > lv and prev["close"] <= lv_prev:
            side = "long"
        else:
            return []
        self.state, self.side, self.line, self.break_time = SNR1State.BROKEN, side, line, df.index[-1]
        return [Log(f"trendline break ({trend}trend) at {bar['close']:.2f}, line {lv:.2f} -> watch for {side}")]

    def _broken(self, t, df, balance, spec) -> list:
        s, short = self.s, self.side == "short"
        bar, prev, bt = df.iloc[-1], df.iloc[-2], df.index[-1]
        lv = line_value(self.line, df, bt)
        if lv is None:
            return self.rearm("line_lost")
        if s.SNR1_CANCEL_ON_RECLAIM and ((bar["close"] > lv) if short else (bar["close"] < lv)):
            return self.rearm("line_reclaimed")
        self.extreme = (max(self.extreme, bar["high"]) if short else min(self.extreme, bar["low"])) \
            if self.extreme is not None else (bar["high"] if short else bar["low"])
        if (bar["high"] >= lv - s.SNR1_PULLBACK_TOL) if short else (bar["low"] <= lv + s.SNR1_PULLBACK_TOL):
            self.touched = True
        if s.SNR1_CONFIRM:          # wait for the engulfing confirmation candle
            engulf = is_bearish_engulfing(prev, bar) if short else is_bullish_engulfing(prev, bar)
        else:                       # no confirmation: enter at the close of the first touch bar
            engulf = True
        if self.touched and engulf:
            return self._plan(t, df, bar, balance, spec)
        if (df.index > self.break_time).sum() >= s.SNR1_PULLBACK_BARS:
            return self.rearm("no_pullback")
        return []

    def _plan(self, t, df, bar, balance, spec) -> list:
        s, short = self.s, self.side == "short"
        entry = float(bar["close"])
        buffer = s.SNR1_STOP_BUFFER_ATR * atr(df, 14) if s.SNR1_STOP_BUFFER_ATR > 0 else s.SNR1_STOP_BUFFER
        stop = self.extreme + buffer if short else self.extreme - buffer
        risk = abs(stop - entry)
        zones = sr_zones(df, df.index[-1], s.SNR1_LOOKBACK, s.SNR1_SWING_N, s.SNR1_ZONE_WIDTH, s.SNR1_MIN_TOUCHES)
        if short:
            targets = sorted((z.top for z in zones if z.top < entry), reverse=True)
        else:
            targets = sorted(z.bottom for z in zones if z.bottom > entry)
        if not targets:
            return self._skip("no_zone", t)
        tp1, tp2 = targets[0], (targets[1] if len(targets) > 1 else None)
        rr1 = abs(entry - tp1) / risk
        if rr1 < s.SNR1_MIN_RR - 1e-9:
            return self._skip("rr_below_min", t)
        lots = size_lots(balance, entry, stop, spec, s.RISK_PCT)
        if lots <= 0:
            return self._skip("min_lot_exceeds_risk", t)
        plan = OrderPlan(self.side, entry, stop, tp1, tp2, lots, rr1, fast=False, market=True)
        self.state = SNR1State.PLACED
        return [Log(f"engulfing at {entry:.2f}: {self.side} stop {stop:.2f} tp1 {tp1:.2f}"), PlaceLimit(plan)]

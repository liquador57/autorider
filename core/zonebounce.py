"""Zone bounce: the second half of SNR1.1 (notes/Strategies/SNR1.md).

watch    -> a 5M engulfing candle bounces off a 3+ touch S/R zone -> market order -> placed
placed   -> filled -> in_trade -> closed -> watch
Long: the engulfing pair's low reaches the zone top, bullish engulfing closes above it. Short: mirror.
Stop beyond the engulfing pair + ZB_STOP_BUFFER. Targets: next opposite zones (same 3+ list), TP1 >= 1.5R.
Both directions; with ZB_TREND_EMA > 0 only with the D1 trend (frames["1d"] = closed daily bars). Risk ZB_RISK_PCT. Feed once per closed 1-minute bar.
"""
from enum import Enum

import pandas as pd

from core.risk import OrderPlan, Skip, size_lots
from core.setup import Log, PlaceLimit
from core.snr1_structure import is_bearish_engulfing, is_bullish_engulfing, sr_zones

M5 = pd.Timedelta("5min")


class ZBState(Enum):
    WATCH = "watch"
    PLACED = "placed"
    IN_TRADE = "in_trade"


class ZoneBounceMachine:
    direction = "zb"          # slot / status name

    def __init__(self, s):
        self.s = s
        self.skips: list[Skip] = []
        self.loss_cap = s.ZB_MAX_LOSSES_PER_DAY    # stop for the day after this many losses (any strategy)
        self.rearm()

    def rearm(self, why: str = "") -> list:
        self.state = ZBState.WATCH
        return [Log(f"rearm: {why}")] if why else []

    def _skip(self, reason: str, t) -> list:
        self.skips.append(Skip(reason, t))
        return [Log(f"skip: {reason}")]

    def wants_bar(self, t, busy: bool) -> bool:
        return pd.Timestamp(t).minute % 5 == 0 and not busy and self.state == ZBState.WATCH

    def notify_filled(self):
        self.state = ZBState.IN_TRADE

    def notify_closed(self):
        self.rearm()

    def on_bar(self, t, frames: dict, balance: float, spec, spread_now, spread_recent) -> list:
        df = frames["5min"]
        if len(df) < 3 or df.index[-1] + M5 != pd.Timestamp(t) or self.state != ZBState.WATCH:
            return []
        s = self.s
        zones = sr_zones(df, df.index[-1], s.SNR1_LOOKBACK, s.SNR1_SWING_N, s.SNR1_ZONE_WIDTH, s.ZB_MIN_TOUCHES)
        if not zones:
            return []
        bar, prev = df.iloc[-1], df.iloc[-2]
        c = float(bar["close"])
        lo, hi = min(float(bar["low"]), float(prev["low"])), max(float(bar["high"]), float(prev["high"]))
        for z in zones:
            if lo <= z.top < c and is_bullish_engulfing(prev, bar):
                return self._plan(pd.Timestamp(t), "long", c, lo - s.ZB_STOP_BUFFER, zones, balance, spec, z,
                                  frames.get("1d"))
            if hi >= z.bottom > c and is_bearish_engulfing(prev, bar):
                return self._plan(pd.Timestamp(t), "short", c, hi + s.ZB_STOP_BUFFER, zones, balance, spec, z,
                                  frames.get("1d"))
        return []

    def _trend_ok(self, side, d1) -> str:
        """'' = allowed; else the skip reason. d1 = closed daily bars only."""
        n = self.s.ZB_TREND_EMA
        if n <= 0:
            return ""
        if d1 is None or len(d1) < n:
            return "htf_trend_no_data"
        close = d1["close"]
        above = float(close.iloc[-1]) > float(close.ewm(span=n, adjust=False).mean().iloc[-1])
        return "" if above == (side == "long") else "htf_trend"

    def _plan(self, t, side, entry, stop, zones, balance, spec, zone, d1=None) -> list:
        s, short = self.s, side == "short"
        why = self._trend_ok(side, d1)
        if why:
            return self._skip(why, t)
        risk = abs(stop - entry)
        if risk <= 0:
            return self._skip("bad_stop", t)
        targets = sorted((z.top for z in zones if z.top < entry), reverse=True) if short \
            else sorted(z.bottom for z in zones if z.bottom > entry)
        if not targets:
            return self._skip("no_zone", t)
        tp1, tp2 = targets[0], (targets[1] if len(targets) > 1 else None)
        rr1 = abs(entry - tp1) / risk
        if rr1 < s.SNR1_MIN_RR - 1e-9:
            return self._skip("rr_below_min", t)
        lots = size_lots(balance, entry, stop, spec, s.ZB_RISK_PCT)
        if lots <= 0:
            return self._skip("min_lot_exceeds_risk", t)
        self.state = ZBState.PLACED
        return [Log(f"zone bounce {side} off {zone.bottom:.2f}-{zone.top:.2f} ({zone.touches}x) at {entry:.2f}: "
                    f"stop {stop:.2f} tp1 {tp1:.2f}"),
                PlaceLimit(OrderPlan(side, entry, stop, tp1, tp2, lots, rr1, fast=False, market=True))]

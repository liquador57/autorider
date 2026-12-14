"""Order planning, position sizing, daily limits, spread guard."""
import math
from dataclasses import dataclass
from statistics import median
from typing import Sequence

import pandas as pd

from core.structure import Direction, Sweep, Zone

EPS = 1e-9


@dataclass(frozen=True)
class SymbolSpec:
    contract_size: float
    tick_size: float
    tick_value: float      # account currency per tick per 1.0 lot
    volume_min: float
    volume_step: float
    volume_max: float
    digits: int


@dataclass(frozen=True)
class OrderPlan:
    direction: Direction
    entry: float
    stop: float
    tp1: float
    tp2: float | None
    lots: float
    rr1: float
    fast: bool = False
    market: bool = False      # True = enter at market now, not a limit at `entry`


@dataclass(frozen=True)
class Skip:
    reason: str
    time: pd.Timestamp | None = None


def size_lots(balance: float, entry: float, stop: float, spec: SymbolSpec, risk_pct: float = 0.02) -> float:
    """Largest lot size (rounded DOWN to the step) that risks <= risk_pct. 0.0 = skip."""
    loss_per_lot = abs(entry - stop) / spec.tick_size * spec.tick_value
    if loss_per_lot <= 0:
        return 0.0
    raw = balance * risk_pct / loss_per_lot
    steps = math.floor(raw / spec.volume_step + EPS)
    decimals = max(0, -int(math.floor(math.log10(spec.volume_step))))
    lots = round(steps * spec.volume_step, decimals)
    if lots < spec.volume_min - EPS:
        return 0.0
    return min(lots, spec.volume_max)


def build_plan(direction: Direction, ob: Zone, sweep: Sweep, pools: list[float], balance: float,
               spec: SymbolSpec, s, fast: bool = False, time=None,
               avg_rng: float | None = None) -> OrderPlan | Skip:
    long = direction == "long"
    if avg_rng:   # volatility-scaled
        buffer, min_stop = s.STOP_BUFFER_RANGE * avg_rng, s.MIN_STOP_RANGE * avg_rng
    else:         # fixed-dollar fallback
        buffer, min_stop = s.STOP_BUFFER, s.MIN_STOP_DISTANCE
    entry = ob.top if long else ob.bottom
    stop = ob.bottom - buffer if long else ob.top + buffer
    if abs(entry - stop) < min_stop:
        stop = sweep.extreme - buffer if long else sweep.extreme + buffer
    risk = abs(entry - stop)

    targets = [p for p in pools if (p > entry if long else p < entry)]
    if not targets:
        return Skip("no_pool", time)
    tp1 = targets[0]
    tp2 = targets[1] if len(targets) > 1 else None
    rr1 = abs(tp1 - entry) / risk
    if rr1 < s.MIN_RR - EPS:
        return Skip("rr_below_min", time)

    lots = size_lots(balance, entry, stop, spec, s.RISK_PCT)
    if lots <= 0:
        return Skip("min_lot_exceeds_risk", time)
    return OrderPlan(direction, entry, stop, tp1, tp2, lots, rr1, fast)


def spread_ok(current: float, recent: Sequence[float], mult: float = 3.0) -> bool:
    if not len(recent):
        return True
    return current <= mult * median(recent) + EPS


class DailyLimits:
    """Per broker day: max trades, max open, stop after N losses."""

    def __init__(self, s):
        self.s = s
        self.day = None
        self.trades = 0
        self.losses = 0

    def _roll(self, t):
        d = pd.Timestamp(t).normalize()
        if d != self.day:
            self.day, self.trades, self.losses = d, 0, 0

    def can_enter(self, t_server, open_trades: int) -> tuple[bool, str]:
        self._roll(t_server)
        if open_trades >= self.s.MAX_OPEN_TRADES:
            return False, "max_open"
        if self.losses >= self.s.MAX_LOSSES_PER_DAY:
            return False, "loss_limit"
        if self.trades >= self.s.MAX_TRADES_PER_DAY:
            return False, "max_trades"
        return True, ""

    def record_open(self, t_server):
        self._roll(t_server)
        self.trades += 1

    def record_close(self, t_server, r: float):
        self._roll(t_server)
        if r < 0:
            self.losses += 1

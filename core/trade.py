"""Lifecycle of one filled trade: TP1 partial, stop to breakeven, TP2 / stop.

Prices passed to on_bar must be the side that closes the trade: bid for longs,
ask (bid + spread) for shorts. If a stop and a target are both inside one bar,
the stop is assumed to have been hit first.
"""
from dataclasses import dataclass, field

import pandas as pd

from core.risk import OrderPlan


@dataclass(frozen=True)
class TP1Hit:
    price: float
    time: pd.Timestamp


@dataclass(frozen=True)
class TP2Hit:
    price: float
    time: pd.Timestamp


@dataclass(frozen=True)
class StopHit:
    price: float
    time: pd.Timestamp


@dataclass(frozen=True)
class BreakevenHit:
    price: float
    time: pd.Timestamp


@dataclass
class TradeState:
    plan: OrderPlan
    opened_at: pd.Timestamp
    can_split: bool = True
    close_fraction: float = 0.5
    be_trigger: float | None = None   # price that moves the stop to be_stop before TP1 (None = off)
    be_stop: float | None = None
    stop: float = field(init=False)
    remaining: float = field(init=False, default=1.0)
    tp1_done: bool = field(init=False, default=False)
    closed: bool = field(init=False, default=False)
    closed_at: pd.Timestamp | None = field(init=False, default=None)
    _fills: list = field(init=False, default_factory=list)   # (fraction, price)

    def __post_init__(self):
        self.stop = self.plan.stop

    @property
    def _long(self):
        return self.plan.direction == "long"

    def _tighter(self, a: float, b: float) -> float:
        return max(a, b) if self._long else min(a, b)

    def _risk(self):
        return abs(self.plan.entry - self.plan.stop)

    def _close(self, fraction, price, t):
        self._fills.append((fraction, price))
        self.remaining -= fraction
        if self.remaining <= 1e-9:
            self.remaining, self.closed, self.closed_at = 0.0, True, t

    def on_bar(self, high: float, low: float, t) -> list:
        if self.closed:
            return []
        p = self.plan
        stop_hit = low <= self.stop if self._long else high >= self.stop
        if stop_hit:
            ev = BreakevenHit(self.stop, t) if self.tp1_done else StopHit(self.stop, t)
            self._close(self.remaining, self.stop, t)
            return [ev]
        if not self.tp1_done:
            if (high >= p.tp1) if self._long else (low <= p.tp1):
                self.tp1_done = True
                if p.tp2 is None or not self.can_split:
                    self._close(self.remaining, p.tp1, t)
                else:
                    self._close(self.close_fraction, p.tp1, t)
                    self.stop = self._tighter(self.stop, p.entry)
                return [TP1Hit(p.tp1, t)]
            if self.be_trigger is not None and ((high >= self.be_trigger) if self._long else (low <= self.be_trigger)):
                self.stop = self._tighter(self.stop, self.be_stop)   # applies from the next bar
                self.be_trigger = None
            return []
        if p.tp2 is not None and ((high >= p.tp2) if self._long else (low <= p.tp2)):
            self._close(self.remaining, p.tp2, t)
            return [TP2Hit(p.tp2, t)]
        return []

    def realized_r(self) -> float:
        sign = 1 if self._long else -1
        return sum(f * sign * (price - self.plan.entry) for f, price in self._fills) / self._risk()

    def force_close(self, price: float, t) -> None:
        """Close what's left at market (e.g. end of data)."""
        if not self.closed:
            self._close(self.remaining, price, t)

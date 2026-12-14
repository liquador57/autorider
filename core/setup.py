"""The trader's checklist as a state machine, one per allowed direction per day.

WAIT_SWEEP -> WAIT_BOS -> ORDER_PLACED -> IN_TRADE -> (back to WAIT_SWEEP)

Feed it once per closed 1-minute bar. `frames` must contain closed bars only.
It never talks to a broker; it returns actions for the caller to carry out.
"""
from dataclasses import dataclass
from enum import Enum

import pandas as pd

from core.clock import friday_cutoff, in_entry_window
from core.levels import Levels
from core.regime import avg_range, entry_tf, is_fast
from core.risk import OrderPlan, Skip, SymbolSpec, build_plan, spread_ok
from core.structure import (Sweep, detect_bos, detect_sweep, equilibrium, find_fvgs, find_ifvgs,
                            find_order_block, liquidity_pools, ob_qualifies)

M15 = pd.Timedelta("15min")
TF_LEN = {"1min": pd.Timedelta("1min"), "5min": pd.Timedelta("5min")}


class State(Enum):
    WAIT_SWEEP = "wait_sweep"
    WAIT_BOS = "wait_bos"
    ORDER_PLACED = "order_placed"
    IN_TRADE = "in_trade"
    DONE = "done"


@dataclass(frozen=True)
class PlaceLimit:
    plan: OrderPlan


@dataclass(frozen=True)
class CancelOrder:
    reason: str


@dataclass(frozen=True)
class Log:
    msg: str


class SetupMachine:
    def __init__(self, direction, levels: Levels, s):
        self.direction = direction
        self.levels = levels
        self.s = s
        self.state = State.WAIT_SWEEP
        self.sweep: Sweep | None = None
        self.tf: str | None = None
        self.avg_rng: float | None = None
        self.plan: OrderPlan | None = None
        self.placed_at: pd.Timestamp | None = None
        self.skips: list[Skip] = []

    # ------------------------------------------------------------ helpers
    def _window_open(self, t) -> bool:
        return in_entry_window(t, self.s) and not friday_cutoff(t, self.s)

    def rearm(self, why: str = "") -> list:
        self.state, self.sweep, self.tf, self.plan, self.placed_at = State.WAIT_SWEEP, None, None, None, None
        return [Log(f"rearm: {why}")] if why else []

    def _skip(self, reason: str, t) -> list:
        self.skips.append(Skip(reason, t))
        return [Log(f"skip: {reason}")] + self.rearm(reason)

    def wants_bar(self, t, busy: bool) -> bool:
        """Should the engine call on_bar at close time t? (busy = a trade or order is open)."""
        t = pd.Timestamp(t)
        if self.state == State.IN_TRADE:
            return False
        if self.state == State.WAIT_SWEEP and (t.minute % 15 or busy):
            return False
        if self.state == State.WAIT_BOS and self.tf == "5min" and t.minute % 5:
            return False
        return True

    # ------------------------------------------------------------ main entry
    def on_bar(self, t, frames: dict, balance: float, spec: SymbolSpec,
               spread_now: float, spread_recent) -> list:
        t = pd.Timestamp(t)
        if self.state == State.WAIT_SWEEP:
            return self._wait_sweep(t, frames)
        if self.state == State.WAIT_BOS:
            return self._wait_bos(t, frames, balance, spec, spread_now, spread_recent)
        if self.state == State.ORDER_PLACED:
            return self._order_placed(t, frames)
        return []

    def _wait_sweep(self, t, frames) -> list:
        m15 = frames["15min"]
        bar_open = t - M15
        if bar_open not in m15.index or not self._window_open(t):
            return []
        sw = detect_sweep(m15.loc[bar_open], t, self.levels, self.direction)
        if sw is None:
            return []
        fast = is_fast(m15, t, self.s.FAST_MULT, self.s.FAST_LOOKBACK)
        self.avg_rng = avg_range(m15, t, self.s.FAST_LOOKBACK)
        self.sweep, self.tf, self.state = sw, entry_tf(fast), State.WAIT_BOS
        return [Log(f"sweep {self.direction} of {sw.level} (extreme {sw.extreme}), "
                    f"{'fast' if fast else 'normal'} -> {self.tf}")]

    def _wait_bos(self, t, frames, balance, spec, spread_now, spread_recent) -> list:
        sw, df = self.sweep, frames[self.tf]
        bos = detect_bos(df, sw, self.direction, self.s.BOS_MAX_BARS, self.s.SWING_N)
        if bos is None:
            if (df.index >= sw.time).sum() >= self.s.BOS_MAX_BARS:
                return self.rearm("setup_expired")
            return []
        ob = find_order_block(df, sw, bos, self.direction)
        if ob is None:
            return self._skip("no_order_block", t)
        move = df[(df.index >= sw.time - M15) & (df.index <= bos.time)]
        gaps = find_fvgs(move, self.direction) + find_ifvgs(df[df.index <= bos.time], self.direction,
                                                           self.s.IFVG_LOOKBACK)
        if not ob_qualifies(ob, equilibrium(sw.extreme, bos.extreme), gaps, self.direction):
            return self._skip("ob_not_in_discount_or_gap", t)
        if not self._window_open(t):
            return self._skip("outside_window", t)
        if not spread_ok(spread_now, spread_recent, self.s.SPREAD_MULT):
            return self._skip("spread", t)
        start = ob.top if self.direction == "long" else ob.bottom
        pools = liquidity_pools(frames["15min"], start, self.direction, self.levels, self.s.EQUAL_TOL,
                                self.s.SWING_N)
        plan = build_plan(self.direction, ob, sw, pools, balance, spec, self.s,
                          fast=(self.tf == "1min"), time=t, avg_rng=self.avg_rng)
        if isinstance(plan, Skip):
            return self._skip(plan.reason, t)
        self.plan, self.placed_at, self.state = plan, t, State.ORDER_PLACED
        return [Log(f"BOS {bos.broken_level} -> order block {ob.bottom}-{ob.top}"), PlaceLimit(plan)]

    def _order_placed(self, t, frames) -> list:
        p = self.plan
        m1 = frames["1min"]
        if len(m1) and m1.index[-1] + pd.Timedelta("1min") == t:
            last = m1.iloc[-1]
            if (last["high"] >= p.tp1) if p.direction == "long" else (last["low"] <= p.tp1):
                return [CancelOrder("tp1_first")] + self.rearm()
        if (frames[self.tf].index >= self.placed_at).sum() >= self.s.ORDER_EXPIRY_BARS:
            return [CancelOrder("expired")] + self.rearm()
        if not self._window_open(t):
            return [CancelOrder("window_end")] + self.rearm()
        return []

    # ------------------------------------------------------------ broker feedback
    def notify_filled(self):
        self.state = State.IN_TRADE

    def notify_closed(self):
        self.rearm()

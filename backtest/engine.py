"""Replay 1-minute history through the strategy core.

Fill model (MT5 bars are bid prices):
  buy limit fills when ask touches: low + spread <= entry
  sell limit fills when bid touches: high >= entry
  longs exit on bid, shorts exit on ask (price + spread)
  on the fill bar only the stop is checked (we can't know the order inside it)
  stop and target in one bar -> stop first (core.trade)
"""
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Callable

import pandas as pd

from core.levels import previous_day_levels
from core.risk import DailyLimits, OrderPlan, Skip, SymbolSpec
from core.setup import CancelOrder, PlaceLimit, SetupMachine
from core.snr1 import SNR1Machine
from core.tl1 import TL1Machine
from core.zonebounce import ZoneBounceMachine
from core.trade import TradeState
from feeds.mt5_data import resample

TF = {"1min": pd.Timedelta("1min"), "5min": pd.Timedelta("5min"), "15min": pd.Timedelta("15min"),
      "1d": pd.Timedelta("1D")}
BIAS_DIRS = {"Bullish": ["long"], "Bearish": ["short"], "Consolidation": [], "both": ["long", "short"]}


@dataclass
class TradeRecord:
    direction: str
    opened: pd.Timestamp
    closed: pd.Timestamp
    entry: float
    stop: float
    tp1: float
    tp2: float | None
    lots: float
    r: float
    pnl: float
    fast: bool
    bias: str
    news_tag: str | None = None
    slot: str = "main"           # SNR1.1: "both" = SNR1, "zb" = zone bounce


@dataclass
class BacktestResult:
    trades: list = field(default_factory=list)
    skips: list = field(default_factory=list)
    equity: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    start_balance: float = 1000.0
    bias_days: dict = field(default_factory=dict)


def _closed(frame: pd.DataFrame, t, tf: pd.Timedelta) -> pd.DataFrame:
    return frame.iloc[: frame.index.searchsorted(t - tf, side="right")]


def _m5_window(m5: pd.DataFrame, day, nxt, history_bars: int) -> pd.DataFrame:
    """Today's 5M bars plus the last `history_bars` bars before today (bar count, so Monday sees Friday)."""
    start = max(0, m5.index.searchsorted(day) - history_bars)
    return m5.iloc[start: m5.index.searchsorted(nxt)]


def _money_risk(plan: OrderPlan, spec: SymbolSpec) -> float:
    return abs(plan.entry - plan.stop) / spec.tick_size * spec.tick_value * plan.lots


def _machines_for(s) -> list:
    """Machines for the 24/5 trendline strategies (kept for the whole run)."""
    if s.STRATEGY == "tl1":
        return [TL1Machine(s)]
    if s.STRATEGY == "snr1.1":
        return [SNR1Machine(s), ZoneBounceMachine(s)]
    return [SNR1Machine(s)]


@dataclass
class _Slot:
    """One order + one trade. SNR1.1 has a slot per machine; every other strategy shares one."""
    pending: tuple | None = None          # (machine, plan)
    trade: TradeState | None = None
    meta: dict = field(default_factory=dict)

    @property
    def busy(self) -> bool:
        return self.pending is not None or self.trade is not None


def apply_spread_table(m1: pd.DataFrame, s) -> pd.DataFrame:
    """Bar spread = max(bar spread, COST_SPREAD_BY_HOUR[server hour])."""
    table = getattr(s, "COST_SPREAD_BY_HOUR", ())
    if not table or not len(m1):
        return m1
    hourly = pd.Series(list(table), dtype=float).to_numpy()[m1.index.hour]
    return m1.assign(spread=m1["spread"].clip(lower=0).combine(pd.Series(hourly, index=m1.index), max))


def rollovers(opened: pd.Timestamp, closed: pd.Timestamp, triple_weekday: int) -> int:
    """Swap nights charged between open and close (server midnights crossed; triple on one weekday)."""
    n = 0
    for d in pd.date_range(opened.normalize() + pd.Timedelta(days=1), closed, freq="D"):
        prev = d - pd.Timedelta(days=1)           # rollover at the end of broker day `prev`
        if prev.weekday() >= 5:
            continue
        n += 3 if prev.weekday() == triple_weekday else 1
    return n


def cost_r(trade: TradeState, closed_at, s, spec) -> tuple[float, float]:
    """(exit slippage in R, swap in R) for a closed trade. Both <= 0 except a positive swap credit."""
    p = trade.plan
    risk = abs(p.entry - p.stop)
    slip = getattr(s, "COST_SLIPPAGE", 0.0)
    targets = {p.tp1} | ({p.tp2} if p.tp2 is not None else set())
    slip_frac = sum(f for f, price in trade._fills if price not in targets)   # stop / BE / forced exits
    slip_r = -slip * slip_frac / risk if risk else 0.0
    rate = getattr(s, "COST_SWAP_LONG" if p.direction == "long" else "COST_SWAP_SHORT", 0.0)
    nights = rollovers(trade.opened_at, closed_at, getattr(s, "COST_SWAP_TRIPLE_WEEKDAY", 2)) if rate else 0
    money = _money_risk(p, spec)
    swap_r = rate * p.lots * nights / money if money else 0.0
    return slip_r, swap_r


def _record(res, trade: TradeState, closed_at, meta, spec, s=None) -> float:
    r = trade.realized_r()
    if s is not None:
        slip_r, swap_r = cost_r(trade, closed_at, s, spec)
        r += slip_r + swap_r
    pnl = r * _money_risk(trade.plan, spec)
    p = trade.plan
    res.trades.append(TradeRecord(p.direction, trade.opened_at, closed_at, p.entry, p.stop, p.tp1, p.tp2,
                                  p.lots, r, pnl, p.fast, meta["bias"], meta["news"], meta["slot"]))
    return pnl


def _target(trade: TradeState) -> float | None:
    p = trade.plan
    return p.tp1 if not trade.tp1_done else p.tp2


def _unclear_order(s, bar_open, trade: TradeState, bar, spr: float, fill: bool = False) -> bool | None:
    """With BT_TICK_RESOLVE on: for an M1 bar whose outcome depends on the order of its high and low,
    return True/False (low first?) from ticks; None = not unclear, or order unknown (old rule applies)."""
    if not getattr(s, "BT_TICK_RESOLVE", False):
        return None
    tgt = _target(trade)
    if tgt is None:
        return None
    long = trade.plan.direction == "long"
    hi, lo = float(bar["high"]), float(bar["low"])
    if not long:
        hi, lo = hi + spr, lo + spr                     # shorts exit on the ask
    reach_t = hi >= tgt if long else lo <= tgt
    reach_s = lo <= trade.stop if long else hi >= trade.stop
    # early breakeven: trigger hit and price back at the new stop in the same bar -> order matters too
    reach_be = trade.be_trigger is not None and trade.be_stop is not None and (
        (hi >= trade.be_trigger and lo <= trade.be_stop) if long else (lo <= trade.be_trigger and hi >= trade.be_stop))
    if not ((reach_t and (fill or reach_s)) or reach_be):
        return None
    from backtest.ticks import low_first
    return low_first(bar_open, fetch=getattr(s, "BT_TICK_FETCH", True))


def be_levels(plan: OrderPlan, s) -> dict:
    """Early breakeven (backtest only): trigger at BE_TRIGGER_R x risk or BE_TRIGGER_TP1 x TP1 distance;
    new stop = entry + BE_LOCK_R x risk + BE_LOCK_USD (negative = deeper, still below entry for longs)."""
    sign = 1 if plan.direction == "long" else -1
    risk = abs(plan.entry - plan.stop)
    r_trig, f_trig = getattr(s, "BE_TRIGGER_R", 0.0), getattr(s, "BE_TRIGGER_TP1", 0.0)
    if r_trig > 0:
        trig = plan.entry + sign * r_trig * risk
    elif f_trig > 0:
        trig = plan.entry + f_trig * (plan.tp1 - plan.entry)
    else:
        return {}
    stop = plan.entry + sign * (getattr(s, "BE_LOCK_R", 0.0) * risk + getattr(s, "BE_LOCK_USD", 0.0))
    if not (sign * (stop - plan.stop) > 0 and sign * (trig - stop) > 0):
        raise ValueError(f"breakeven lock {stop:.2f} must sit between the stop {plan.stop:.2f} "
                         f"and the trigger {trig:.2f}")
    return {"be_trigger": trig, "be_stop": stop}


def walk_bar(trade: TradeState, bar, spr: float, lowfirst: bool, t, pending: bool = False) -> None:
    """Feed the bar to the trade as 3 straight legs: open -> first extreme -> second extreme -> close.
    pending=True: a limit not yet reached at the open fills on the first leg that touches the entry."""
    from backtest.ticks import path_points
    pts = path_points(float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"]), lowfirst)
    walk_points(trade, pts, spr, t, pending)


def _full_points(s, bar_open, bar) -> list[float] | None:
    """Slow mode (BT_TICK_FULL): the bar's tick path, or None (no ticks -> fast rules)."""
    if not getattr(s, "BT_TICK_FULL", False):
        return None
    from backtest.ticks import minute_points
    return minute_points(bar_open, float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"]),
                         fetch=getattr(s, "BT_TICK_FETCH", True))


def walk_points(trade: TradeState, pts, spr: float, t, pending: bool = False) -> None:
    """Feed a price path (bid) to the trade, one straight leg at a time."""
    p = trade.plan
    long = p.direction == "long"
    off = 0.0 if long else spr                           # trade levels compare to bid (long) / ask (short)
    for a, b in zip(pts[:-1], pts[1:]):
        if trade.closed:
            return
        hi, lo = max(a, b) + off, min(a, b) + off
        if pending:
            touched = (lo + spr - off <= p.entry) if long else (hi - off >= p.entry)
            if not touched:
                continue
            pending = False
            if long:                                     # rest of the fill leg: stop only (it moves away from target)
                trade.on_bar(min(hi, p.entry), lo, t)
            else:
                trade.on_bar(hi, max(lo, p.entry), t)
            continue
        trade.on_bar(hi, lo, t)


def run_backtest(m1: pd.DataFrame, d1: pd.DataFrame, spec: SymbolSpec, s,
                 bias_lookup: Callable[[date], str], start_balance: float = 1000.0,
                 news_lookup: Callable[[pd.Timestamp], str | None] | None = None) -> BacktestResult:
    res = BacktestResult(start_balance=start_balance)
    m1 = apply_spread_table(m1, s)
    slip = getattr(s, "COST_SLIPPAGE", 0.0)
    m5, m15 = resample(m1, "5min"), resample(m1, "15min")
    balance = start_balance
    equity = {m1.index[0]: balance} if len(m1) else {}
    limits = DailyLimits(s)
    per_machine = s.STRATEGY == "snr1.1"
    slots: dict[str, _Slot] = {}

    def slot_key(mach) -> str:
        return mach.direction if per_machine else "main"

    def slot_of(mach) -> _Slot:
        return slots.setdefault(slot_key(mach), _Slot())

    snr1 = s.STRATEGY in ("snr1", "tl1", "snr1.1")      # 24/5 trendline strategies
    run_machines = _machines_for(s) if snr1 else None    # one set for the whole run

    for day, m1_today in m1.groupby(m1.index.normalize()):
        nxt = day + pd.Timedelta(days=1)
        if snr1:
            bias, machines = "n/a", run_machines
            m5_day = _m5_window(m5, day, nxt, history_bars=2 * s.SNR1_LOOKBACK + 50)
        else:
            levels = previous_day_levels(d1, day)
            if levels is None:
                res.skips.append(Skip("no_previous_day", day))
                continue
            bias = "both" if s.BIAS_MODE == "both" else bias_lookup(day.date())
            machines = [SetupMachine(d, levels, s) for d in BIAS_DIRS.get(bias, [])]
            m5_day = m5[(m5.index >= day - pd.Timedelta(hours=3)) & (m5.index < nxt)]
        res.bias_days[day.date()] = bias

        frames_full = {
            "15min": m15[(m15.index >= day - pd.Timedelta(days=3)) & (m15.index < nxt)].iloc[-(s.FAST_LOOKBACK + 200):],
            "5min": m5_day,
            "1min": m1[(m1.index >= day - pd.Timedelta(hours=1)) & (m1.index < nxt)],
            "1d": d1,                       # sliced to closed bars per step (zone bounce trend filter)
        }
        spreads = m1_today["spread"].to_numpy()

        for i, (o, bar) in enumerate(m1_today.iterrows()):
            t = o + TF["1min"]
            spr = float(bar["spread"])
            bid_h, bid_l = float(bar["high"]), float(bar["low"])

            for key, sl in slots.items():
                # 1) pending fill
                if sl.pending is not None:
                    mach, plan = sl.pending
                    long = plan.direction == "long"
                    if plan.market:   # market order: filled at this bar's open (ask for longs, bid for shorts)
                        plan = replace(plan, entry=float(bar["open"]) + (spr + slip if long else -slip))
                    if plan.market or ((bid_l + spr <= plan.entry) if long else (bid_h >= plan.entry)):
                        can_split = s.TP1_CLOSE_FRACTION <= 0 or plan.lots * s.TP1_CLOSE_FRACTION >= spec.volume_min - 1e-9
                        sl.trade = TradeState(plan, t, can_split=can_split, close_fraction=s.TP1_CLOSE_FRACTION,
                                              **be_levels(plan, s))
                        sl.meta = {"bias": bias, "machine": mach, "slot": key,
                                   "news": news_lookup(t) if news_lookup else None}
                        mach.notify_filled()
                        limits.record_open(t)
                        sl.pending = None
                        pts = _full_points(s, o, bar)
                        lf = None if pts is not None else _unclear_order(s, o, sl.trade, bar, spr, fill=True)
                        if pts is not None:     # slow mode: every tick leg of the fill bar
                            walk_points(sl.trade, pts, spr, t, pending=not plan.market)
                        elif lf is not None:    # target also inside the fill bar: replay the bar's path
                            walk_bar(sl.trade, bar, spr, lf, t, pending=not plan.market)
                        # fill bar: stop only
                        elif long:
                            sl.trade.on_bar(min(bid_h, plan.entry), bid_l, t)
                        else:
                            sl.trade.on_bar(bid_h + spr, max(bid_l + spr, plan.entry), t)

                # 2) open trade management
                elif sl.trade is not None and not sl.trade.closed:
                    pts = _full_points(s, o, bar)
                    lf = None if pts is not None else _unclear_order(s, o, sl.trade, bar, spr)
                    if pts is not None:         # slow mode: every tick leg
                        walk_points(sl.trade, pts, spr, t)
                    elif lf is not None:        # stop and target both inside this bar: replay its path
                        walk_bar(sl.trade, bar, spr, lf, t)
                    elif sl.trade.plan.direction == "long":
                        sl.trade.on_bar(bid_h, bid_l, t)
                    else:
                        sl.trade.on_bar(bid_h + spr, bid_l + spr, t)

                if sl.trade is not None and sl.trade.closed:
                    balance += _record(res, sl.trade, sl.trade.closed_at, sl.meta, spec, s)
                    equity[t] = balance
                    limits.record_close(t, sl.trade.realized_r())
                    sl.meta["machine"].notify_closed()
                    sl.trade = None

            # 3) strategy machines
            recent = spreads[max(0, i - s.SPREAD_LOOKBACK):i]
            for mach in machines:
                if not mach.wants_bar(t, slot_of(mach).busy):
                    continue            # also enforces one position/order per slot
                frames = {k: _closed(f, t, TF[k]) for k, f in frames_full.items()}
                for act in mach.on_bar(t, frames, balance, spec, spr, recent):
                    sl = slot_of(mach)
                    if isinstance(act, PlaceLimit):
                        ok, why = limits.can_enter(t, sum(x.busy for x in slots.values()))
                        cap = getattr(mach, "loss_cap", None)
                        if ok and cap is not None and limits.losses >= cap:
                            ok, why = False, f"{mach.direction}_loss_cap"
                        if ok and sl.busy:
                            ok, why = False, "max_open"
                        if ok:
                            sl.pending = (mach, act.plan)
                        else:
                            res.skips.append(Skip(why, t))
                            mach.rearm(why)
                    elif isinstance(act, CancelOrder):
                        if sl.pending is not None and sl.pending[0] is mach:
                            sl.pending = None
        if not snr1:
            for mach in machines:
                res.skips.extend(mach.skips)
        for sl in slots.values():
            if sl.pending is not None and not sl.pending[1].market:
                sl.pending = None   # limit orders never survive the broker day (window ends at KL midnight)

    if snr1:
        for mach in run_machines:
            res.skips.extend(mach.skips)

    if len(m1):
        last_t = m1.index[-1] + TF["1min"]
        for sl in slots.values():
            if sl.trade is not None and not sl.trade.closed:
                sl.trade.force_close(float(m1["close"].iloc[-1]), last_t)
                balance += _record(res, sl.trade, last_t, sl.meta, spec, s)
                equity[last_t] = balance
    res.equity = pd.Series(equity, dtype=float).sort_index()
    return res

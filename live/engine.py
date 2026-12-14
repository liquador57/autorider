"""Live demo trading loop: MT5 bars -> strategy core -> MT5 orders.

Runs every ~5 s. Decisions happen once per closed 1-minute bar; TP1 partials and
fills are checked on every loop. Everything is written to data/journal.jsonl.
"""
import math
from dataclasses import replace
import time
import traceback

import pandas as pd

from bias.gemini_bias import get_bias
from core.clock import server_to_kl
from core.levels import previous_day_levels
from core.risk import DailyLimits
from core.setup import CancelOrder, Log, PlaceLimit, SetupMachine
from core.snr1 import SNR1Machine
from core.tl1 import TL1Machine
from core.zonebounce import ZoneBounceMachine
from feeds.mt5_data import _rates_to_df, connect, verify_server_offset
from feeds.news import fetch_week, tag_for
from live import broker, journal

BIAS_DIRS = {"Bullish": ["long"], "Bearish": ["short"], "Consolidation": [], "both": ["long", "short"]}
TFLEN = {"M1": "1min", "M5": "5min", "M15": "15min", "H4": "4h", "D1": "1D"}


def _round_down(x, step):
    return round(math.floor(x / step + 1e-9) * step, 8)


class LiveEngine:
    def __init__(self, s):
        import MetaTrader5 as mt5
        self.mt5, self.s = mt5, s
        self.spec, acc = connect(s)
        broker.guard_account(acc, s)
        self.point = acc["point"]
        self.day = self.levels = self.bias = self.last_t = None
        self.machines: list[SetupMachine] = []
        self.limits = DailyLimits(s)
        # one order + one trade per slot. SNR1.1: a slot per machine ("both" = SNR1, "zb" = zone bounce);
        # every other strategy: one shared slot "main".
        self.pending: dict[str, dict] = {}
        self.trade: dict[str, dict] = {}
        self.news = []
        obs, exp = verify_server_offset(s.SYMBOL)
        journal.append(s, {"type": "start", "account": acc["login"], "server": acc["server"],
                           "demo": acc["is_demo"], "currency": acc["currency"], "balance": acc["balance"],
                           "server_utc_offset": obs, "expected_offset": exp, "strategy": s.STRATEGY})
        if obs != exp:
            journal.append(s, {"type": "warning", "msg": f"server UTC offset {obs} != NY+7 rule {exp}; "
                                                          "session window may be shifted"})
        self._recover()

    # ------------------------------------------------------------ data
    def _bars(self, tf: str, n: int, now: pd.Timestamp) -> pd.DataFrame:
        rates = self.mt5.copy_rates_from_pos(self.s.SYMBOL, getattr(self.mt5, f"TIMEFRAME_{tf}"), 0, n)
        df = _rates_to_df(rates, self.point)
        return df[df.index + pd.Timedelta(TFLEN[tf]) <= now]

    def _last_m1_close(self, now: pd.Timestamp):
        """Close time of the newest closed M1 bar, from 2 bars only (or None)."""
        rates = self.mt5.copy_rates_from_pos(self.s.SYMBOL, self.mt5.TIMEFRAME_M1, 0, 2)
        if rates is None or len(rates) == 0:
            return None
        closes = [pd.Timestamp(int(r["time"]), unit="s") + pd.Timedelta("1min") for r in rates]
        done = [c for c in closes if c <= now]
        return done[-1] if done else None

    # ------------------------------------------------------------ restart safety
    def _recover(self):
        for o in broker.orders(self.s):
            broker.cancel(o.ticket)
            journal.append(self.s, {"type": "recover", "msg": f"cancelled leftover order {o.ticket}"})
        today = journal.read_today(self.s)
        for e in today:
            if e.get("type") == "filled":
                self.limits.record_open(pd.Timestamp.now())
            if e.get("type") == "closed":
                self.limits.record_close(pd.Timestamp.now(), float(e.get("r", 0)))
        filled = [e for e in journal.read_all(self.s) if e.get("type") == "filled"]
        for p in broker.positions(self.s):
            mine = [e for e in filled if e.get("ticket") == p.ticket]
            last = mine[-1] if mine else (filled[-1] if filled else {})
            slot = mine[-1].get("slot") if mine else None
            if not slot:
                slot = "main" if self.s.STRATEGY != "snr1.1" else f"adopted-{p.ticket}"
            self.trade[slot] = {"machine": None, "position_id": p.ticket, "direction": last.get("direction"),
                                "entry": last.get("entry", p.price_open), "tp1": last.get("tp1"),
                                "split": False, "tp1_done": True, "volume0": p.volume,
                                "money_risk": last.get("money_risk") or 0.0, "news": None}
            journal.append(self.s, {"type": "recover", "msg": f"adopted open position {p.ticket} (slot {slot}); "
                                                              "broker SL/TP will manage it"})

    # ------------------------------------------------------------ slots
    def _slot(self, mach) -> str:
        return mach.direction if self.s.STRATEGY == "snr1.1" else "main"

    def _busy(self, mach) -> bool:
        if self.s.STRATEGY == "snr1.1":
            k = self._slot(mach)
            return k in self.trade or k in self.pending
        return bool(self.trade or self.pending)

    # ------------------------------------------------------------ day setup
    def _new_day(self, day: pd.Timestamp, now):
        self.day = day
        d1 = self._bars("D1", 130, now)
        self.levels = previous_day_levels(d1, day)
        if self.s.STRATEGY in ("snr1", "tl1", "snr1.1"):   # 24/5, no bias; machines kept across days
            want = {"tl1": [TL1Machine], "snr1": [SNR1Machine],
                    "snr1.1": [SNR1Machine, ZoneBounceMachine]}[self.s.STRATEGY]
            if [type(m) for m in self.machines] != want:
                self.machines = [cls(self.s) for cls in want]
            self.bias = "n/a"
            self.news = fetch_week(self.s)
            lv = vars(self.levels) if self.levels else {}
            journal.append(self.s, {"type": "day", "day": str(day.date()), "bias": self.bias,
                                    "pdh": lv.get("pdh"), "pdl": lv.get("pdl")})
            return
        if self.levels is None:
            self.machines, self.bias = [], "none"
            journal.append(self.s, {"type": "day", "msg": "no previous-day bar; no trading today"})
            return
        if self.s.BIAS_MODE == "both":
            self.bias = "both"
        else:
            try:
                self.bias = get_bias(day.date(), self.s, d1, self._bars("H4", 120, now), self.levels)
            except Exception as e:  # noqa: BLE001 - any failure means no bias -> no trades
                self.bias = "Consolidation"
                journal.append(self.s, {"type": "error", "msg": f"bias unavailable: {e}"})
        self.machines = [SetupMachine(d, self.levels, self.s) for d in BIAS_DIRS.get(self.bias, [])]
        self.news = fetch_week(self.s)
        journal.append(self.s, {"type": "day", "day": str(day.date()), "bias": self.bias,
                                "pdh": self.levels.pdh, "pdl": self.levels.pdl})

    # ------------------------------------------------------------ orders / trades
    def _check_pending(self, now):
        for slot in list(self.pending):
            self._check_one_pending(slot, now)

    def _check_one_pending(self, slot, now):
        p = self.pending[slot]
        if any(o.ticket == p["ticket"] for o in broker.orders(self.s)):
            return
        held = {tr["position_id"] for tr in self.trade.values()}
        free = [x for x in broker.positions(self.s) if x.ticket not in held]
        pos = [x for x in free if x.ticket == p["ticket"]] or free     # MT5: position ticket = opening order
        if pos:
            fill = float(getattr(pos[0], "price_open", 0) or p["plan"].entry)
            plan = replace(p["plan"], entry=fill)          # breakeven and R use the real fill price
            money = abs(plan.entry - plan.stop) / self.spec.tick_size * self.spec.tick_value * plan.lots
            utc = server_to_kl(now).tz_convert("UTC").tz_localize(None)
            tr = {"machine": p["machine"], "position_id": pos[0].ticket, "direction": plan.direction,
                  "entry": plan.entry, "tp1": plan.tp1, "split": p["split"], "tp1_done": False,
                  "volume0": pos[0].volume, "money_risk": money, "news": tag_for(utc, self.news)}
            self.trade[slot] = tr
            p["machine"].notify_filled()
            self.limits.record_open(now)
            journal.append(self.s, {"type": "filled", "slot": slot, "ticket": pos[0].ticket,
                                    "direction": plan.direction, "entry": plan.entry,
                                    "stop": plan.stop, "tp1": plan.tp1, "tp2": plan.tp2, "lots": plan.lots,
                                    "money_risk": money, "news": tr["news"]})
        else:
            p["machine"].rearm("order_gone")
            journal.append(self.s, {"type": "log", "msg": "order disappeared without a position (cancelled?)"})
        del self.pending[slot]

    def _manage_trade(self, tick, now):
        if not self.trade:
            return
        open_pos = broker.positions(self.s)
        for slot in list(self.trade):
            self._manage_one(slot, open_pos, tick, now)

    def _manage_one(self, slot, open_pos, tick, now):
        tr = self.trade[slot]
        pos = [x for x in open_pos if x.ticket == tr["position_id"]]
        if not pos:
            profit = broker.position_profit(tr["position_id"])
            r = profit / tr["money_risk"] if tr["money_risk"] else 0.0
            self.limits.record_close(now, r)
            if tr["machine"] is not None:
                tr["machine"].notify_closed()
            journal.append(self.s, {"type": "closed", "slot": slot, "direction": tr["direction"],
                                    "profit": round(profit, 2), "r": round(r, 2), "news": tr["news"]})
            del self.trade[slot]
            return
        if tr["split"] and not tr["tp1_done"]:
            long = tr["direction"] == "long"
            if (tick.bid >= tr["tp1"]) if long else (tick.ask <= tr["tp1"]):
                vol = _round_down(tr["volume0"] * self.s.TP1_CLOSE_FRACTION, self.spec.volume_step)
                if vol > 0:      # fraction 0 (e.g. SNR1_PARTIAL off): no close, only stop -> entry, like the backtest
                    broker.partial_close(pos[0], vol, self.s)
                broker.move_sl(pos[0], tr["entry"], self.s)
                tr["tp1_done"] = True
                journal.append(self.s, {"type": "tp1", "closed_volume": vol, "stop_to": tr["entry"]})

    def _act(self, mach, act, t):
        if isinstance(act, Log):
            journal.append(self.s, {"type": "log", "dir": mach.direction, "msg": act.msg})
        elif isinstance(act, CancelOrder):
            slot = self._slot(mach)
            if slot in self.pending and self.pending[slot]["machine"] is mach:
                try:
                    broker.cancel(self.pending[slot]["ticket"])
                except RuntimeError as e:
                    journal.append(self.s, {"type": "error", "msg": str(e)})
                del self.pending[slot]
                journal.append(self.s, {"type": "cancelled", "reason": act.reason})
        elif isinstance(act, PlaceLimit):
            ok, why = self.limits.can_enter(t, len(self.trade) + len(self.pending))
            cap = getattr(mach, "loss_cap", None)
            if ok and cap is not None and self.limits.losses >= cap:
                ok, why = False, f"{mach.direction}_loss_cap"
            if not ok:
                mach.rearm(why)
                journal.append(self.s, {"type": "skip", "reason": why})
                return
            plan = act.plan
            split = plan.tp2 is not None and (self.s.TP1_CLOSE_FRACTION <= 0 or
                _round_down(plan.lots * self.s.TP1_CLOSE_FRACTION, self.spec.volume_step) >= self.spec.volume_min)
            try:
                ticket = broker.place_limit(plan, self.s, plan.tp2 if split else plan.tp1)
            except RuntimeError as e:
                mach.rearm("order_rejected")
                journal.append(self.s, {"type": "error", "msg": str(e)})
                return
            self.pending[self._slot(mach)] = {"machine": mach, "plan": plan, "ticket": ticket, "split": split}
            journal.append(self.s, {"type": "placed", "slot": self._slot(mach), "direction": plan.direction, "entry": plan.entry,
                                    "stop": plan.stop, "tp1": plan.tp1, "tp2": plan.tp2, "lots": plan.lots,
                                    "rr1": round(plan.rr1, 2), "fast": plan.fast})

    # ------------------------------------------------------------ one loop
    def step(self):
        tick = self.mt5.symbol_info_tick(self.s.SYMBOL)
        if tick is None:
            return
        now = pd.Timestamp(tick.time, unit="s")
        self._manage_trade(tick, now)
        self._check_pending(now)
        if self._last_m1_close(now) == self.last_t:      # cheap probe: no new closed bar -> skip full fetch
            return
        m1 = self._bars("M1", 400, now)
        if m1.empty:
            return
        t = m1.index[-1] + pd.Timedelta("1min")
        if t == self.last_t:
            return
        self.last_t = t
        if t.normalize() != self.day:
            self._new_day(t.normalize(), now)
        frames = {"1min": m1, "5min": self._bars("M5", 400, now), "15min": self._bars("M15", 400, now),
                  "1d": self._bars("D1", 300, now)}      # closed daily bars (zone bounce trend filter)
        balance = self.mt5.account_info().balance
        spread_now, recent = tick.ask - tick.bid, list(m1["spread"].iloc[-self.s.SPREAD_LOOKBACK:])
        for mach in self.machines:
            if not mach.wants_bar(t, self._busy(mach)):
                continue
            for act in mach.on_bar(t, frames, balance, self.spec, spread_now, recent):
                self._act(mach, act, t)

    def status(self) -> dict:
        st = {"day": str(self.day.date()) if self.day is not None else None, "bias": self.bias,
              "levels": vars(self.levels) if self.levels else None,
              "machines": {m.direction: m.state.value for m in self.machines},
              "pending": bool(self.pending), "in_trade": bool(self.trade)}
        locked = next((m for m in self.machines if getattr(m, "line", None) is not None), None)
        if locked is not None:      # SNR1/TL1 after a break: the line it waits on (for the dashboard)
            ln = locked.line
            st["line"] = {"side": locked.side, "t0": str(ln.t0), "p0": ln.p0, "t1": str(ln.t1), "p1": ln.p1}
        return st


def run(s, interval: float = 5.0):
    eng = LiveEngine(s)
    print("Live engine running on", "DEMO" if not s.ALLOW_LIVE else "ACCOUNT", "- Ctrl+C to stop.")
    last_status = None
    while True:
        try:
            eng.step()
            st = eng.status()
            if st != last_status:
                journal.append(s, {"type": "status", **{k: v for k, v in st.items() if k != "levels"}})
                print(st, flush=True)
                last_status = st
        except KeyboardInterrupt:
            journal.append(s, {"type": "stop"})
            raise
        except Exception as e:  # noqa: BLE001 - keep running; MT5 hiccups are common
            journal.append(s, {"type": "error", "msg": f"{type(e).__name__}: {e}",
                               "trace": traceback.format_exc(limit=3)})
            time.sleep(10)
            eng.mt5.initialize()
        time.sleep(interval)

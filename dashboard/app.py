"""Local status page at http://127.0.0.1:8080 — reads the journal and (optionally) MT5."""
from flask import Flask, abort, jsonify, render_template, send_file

from dashboard.overlay import snr1_overlay
from dashboard.setup_status import snr1_status, zb_status
from dashboard.snapshots import KINDS, make_shots, pair_trades
from live import journal

TRENDLINE = ("snr1", "tl1", "snr1.1")
def bot_listening(port: int | None = None) -> bool | None:
    """Is run_live.py alive? It holds a localhost port as its single-instance lock (live/lock.py) for its whole life.
    Checked with netstat (connecting would fill the bot's never-accepted backlog). None = can't tell."""
    import subprocess

    from live.lock import BOT_PORT
    try:
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, timeout=5,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    want = f"127.0.0.1:{port or BOT_PORT}"
    return any(len(f) >= 4 and f[1] == want and f[3] == "LISTENING" for f in (ln.split() for ln in out.splitlines()))


def _cached(fn, ttl: float = 10.0):
    import threading
    import time
    box, lock = {"t": float("-inf"), "v": None}, threading.Lock()

    def get():
        with lock:
            if time.monotonic() - box["t"] >= ttl:
                box["v"], box["t"] = fn(), time.monotonic()
            return box["v"]
    return get


NAMES = {"snr1": "SNR1 trendline break", "snr1.1": "SNR1.1 trendline break + zone bounce", "tl1": "TL1 trendline bounce", "liquidity_sweep": "liquidity-sweep"}


def _mt5_reader(s):
    import MetaTrader5 as mt5
    from feeds.mt5_data import _rates_to_df

    def account():
        if not mt5.initialize():
            return None
        a = mt5.account_info()
        if a is None:
            return None
        pos = [p for p in (mt5.positions_get(symbol=s.SYMBOL) or []) if p.magic == s.MAGIC]
        trades = [{"volume": p.volume, "price_open": p.price_open, "sl": p.sl, "tp": p.tp, "profit": p.profit,
                   "ticket": p.ticket, "type": "long" if p.type == mt5.POSITION_TYPE_BUY else "short"} for p in pos]
        return {"login": a.login, "server": a.server, "currency": a.currency, "balance": a.balance,
                "equity": a.equity, "demo": a.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO,
                "open_trade": trades[0] if trades else None,      # kept for older pages
                "open_trades": trades}                            # SNR1.1 can hold two

    def bars():
        """Chart frame: 5M for the trendline strategies (their timeframe), else 15M. Last bar may be forming."""
        if not mt5.initialize():
            return None
        info = mt5.symbol_info(s.SYMBOL)
        if info is None:
            return None
        tf = mt5.TIMEFRAME_M5 if s.STRATEGY in TRENDLINE else mt5.TIMEFRAME_M15
        return _rates_to_df(mt5.copy_rates_from_pos(s.SYMBOL, tf, 0, 200), info.point)

    def setup_frames():
        """Closed 5M + D1 bars and the bid, for the setup panel (bar 0 = still forming, skipped)."""
        if not mt5.initialize():
            return None
        info, tick = mt5.symbol_info(s.SYMBOL), mt5.symbol_info_tick(s.SYMBOL)
        if info is None or tick is None:
            return None
        m5 = _rates_to_df(mt5.copy_rates_from_pos(s.SYMBOL, mt5.TIMEFRAME_M5, 1, 300), info.point)
        d1 = _rates_to_df(mt5.copy_rates_from_pos(s.SYMBOL, mt5.TIMEFRAME_D1, 1, 300), info.point)
        return m5, d1, float(tick.bid)

    return account, bars, setup_frames


def create_app(s, use_mt5: bool = True, key_checker=None, settings_loader=None, bot_probe=None) -> Flask:
    from config import load
    from dashboard.keycheck import KeyChecker, key_status

    app = Flask(__name__)
    account, bars, setup_frames = (_mt5_reader(s) if use_mt5 else (lambda: None, lambda: None, lambda: None))
    checker = key_checker or KeyChecker()
    reload_settings = settings_loader or (lambda: load(DATA_DIR=s.DATA_DIR))
    alive = bot_probe or (_cached(bot_listening) if use_mt5 else (lambda: None))   # True / False / None = unknown

    def bot_state(ev):
        """running / stopped / down (journal says running but the process is gone: crash, closed window, reboot)."""
        life = next((e for e in reversed(ev) if e.get("type") in ("start", "stop")), {})
        st = {"start": "running", "stop": "stopped"}.get(life.get("type"), "unknown")
        if st == "running" and alive() is False:
            st = "down"
        return {"state": st, "since": life.get("ts"), "last_event": ev[-1].get("ts") if ev else None}

    @app.get("/api/gemini")
    def gemini():
        return jsonify(key_status(reload_settings(), checker))

    def safe(fn, default):
        try:
            return fn()
        except Exception:  # noqa: BLE001 - dashboard must never crash on MT5 hiccups
            return default

    @app.get("/")
    def index():
        return render_template("index.html", symbol=s.SYMBOL, strategy=NAMES.get(s.STRATEGY, s.STRATEGY),
                               tf="5M" if s.STRATEGY in TRENDLINE else "15M", zb=s.STRATEGY == "snr1.1")

    @app.get("/api/state")
    def state():
        ev = journal.read_all(s)
        day = next((e for e in reversed(ev) if e.get("type") == "day"), {})
        status = next((e for e in reversed(ev) if e.get("type") == "status"), {})
        bot = bot_state(ev)
        return jsonify({
            "bot": bot,
            "account": safe(account, None),
            "bias": day.get("bias"),
            "levels": {"pdh": day["pdh"], "pdl": day["pdl"]} if "pdh" in day else None,
            "machines": status.get("machines", {}) if bot["state"] == "running" else {},   # a dead bot watches nothing
            "strategy": s.STRATEGY,
            "events": [e for e in ev if e.get("type") != "status"][-40:][::-1],
        })

    @app.get("/api/trades")
    def trades():
        ev = journal.read_all(s)
        ticket_of = {id(p["closed"]): p["ticket"] for p in pair_trades(ev) if p["closed"]}
        closed = [{**e, "ticket": ticket_of.get(id(e))} for e in ev if e.get("type") == "closed"]
        rs = [float(e.get("r") or 0) for e in closed]   # a null r must not 500 the page
        wins = sum(1 for r in rs if r > 0)
        return jsonify({"trades": closed[::-1], "stats": {
            "trades": len(rs), "wins": wins, "win_rate": round(100 * wins / len(rs), 1) if rs else 0.0,
            "total_r": round(sum(rs), 2), "profit": round(sum(float(e.get("profit") or 0) for e in closed), 2)}})

    @app.get("/api/shot/<int:ticket>/<kind>.png")
    def api_shot(ticket, kind):
        """Chart of a trade at entry / at exit (rendered from MT5 history on first view, then cached)."""
        if kind not in KINDS:
            abort(404)
        pair = next((p for p in pair_trades(journal.read_all(s)) if p["ticket"] == ticket), None)
        if pair is None:
            abort(404)
        path = safe(lambda: make_shots(s, ticket, pair).get(kind), None) if use_mt5 else None
        from dashboard.snapshots import shot_path
        path = path or (shot_path(s, ticket, kind) if shot_path(s, ticket, kind).exists() else None)
        if path is None:
            abort(404)
        return send_file(path.resolve(), mimetype="image/png", max_age=3600)

    def bar_rows(df):
        return [{"time": int(t.timestamp()), "open": r.open, "high": r.high, "low": r.low, "close": r.close}
                for t, r in df.iterrows()]

    @app.get("/api/bars")
    def api_bars():
        df = safe(bars, None)
        return jsonify(bar_rows(df) if df is not None and len(df) else [])

    @app.get("/api/overlay")
    def api_overlay():
        """Trendline + S/R zones the bot sees now; the locked line if a setup is live."""
        if s.STRATEGY not in TRENDLINE:
            return jsonify(None)
        df = safe(bars, None)
        if df is None or not len(df):
            return jsonify(None)
        ev = journal.read_all(s)
        last = next((e for e in reversed(ev) if e.get("type") in ("status", "start", "stop")), {})
        live_line = last.get("type") == "status" and bot_state(ev)["state"] == "running"
        locked = last.get("line") if live_line else None   # ignore a stopped or dead bot's line
        return jsonify(safe(lambda: snr1_overlay(df, s, locked), None))

    @app.get("/api/setups")
    def api_setups():
        """Step-by-step status of SNR1 and zone bounce for the ☰ panel."""
        out = {"snr1": None, "zb": None}
        if s.STRATEGY not in ("snr1", "snr1.1") or bot_state(journal.read_all(s))["state"] == "down":
            return jsonify(out)                       # a dead bot's last setup is stale: show nothing
        fr = safe(setup_frames, None)
        if fr is None:
            return jsonify(out)
        m5, d1, bid = fr
        ev = journal.read_all(s)
        out["snr1"] = safe(lambda: snr1_status(m5, s, ev), None)
        if s.STRATEGY == "snr1.1":
            out["zb"] = safe(lambda: zb_status(m5, d1, s, ev, bid), None)
        return jsonify(out)

    return app

"""Read-only Telegram commands: /status, /trades, /help.

Answers only the chat in TELEGRAM_CHAT_ID; everyone else is ignored. No command can trade.
Numbers come from the dashboard (http://127.0.0.1:8080, which has its own MT5 link); if the
dashboard is down it falls back to the journal only, so this thread never touches MT5 itself.
"""
import threading
import time

import requests

PART = {"both": "SNR1", "zb": "Zone bounce"}
DASHBOARD = "http://127.0.0.1:8080"
HELP = ("Commands (read-only, nothing here can trade):\n"
        "/status – bot, account, setup state, open trades, today\n"
        "/trades – last closed trades\n"
        "/help – this list")
MENU = [{"command": "status", "description": "Bot, account, setups, open trades"},
        {"command": "trades", "description": "Last closed trades"},
        {"command": "help", "description": "What I can do"}]


def _f(v, nd=2):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "–"


def status_text(st: dict, tr: dict, s) -> str:
    a, b = st.get("account"), st.get("bot") or {}
    since = str(b.get("since") or "").replace("T", " ")[11:16]
    lines = [f"📊 {s.SYMBOL} · {s.STRATEGY}",
             f"Bot: {b.get('state', 'unknown')}" + (f" since {since}" if since else "")]
    if a:
        lines.append(f"{'DEMO' if a.get('demo') else '⚠️ REAL MONEY'} · balance {_f(a.get('balance'))} "
                     f"{a.get('currency', '')} · equity {_f(a.get('equity'))}")
    else:
        lines.append("MT5 not connected (or dashboard not running) – account numbers unavailable")
    mach = st.get("machines") or {}
    lines.append("Setups: " + (" · ".join(f"{PART.get(k, k)}: {v}" for k, v in mach.items()) or "idle"))
    ots = (a or {}).get("open_trades") or []
    if ots:
        for ot in ots:
            lines.append(f"Open: {str(ot.get('type')).upper()} {ot.get('volume')} @ {_f(ot.get('price_open'))} · "
                         f"SL {_f(ot.get('sl'))} · TP {_f(ot.get('tp'))} · {float(ot.get('profit') or 0):+.2f}")
    else:
        lines.append("Open trades: none")
    lv = st.get("levels")
    if lv:
        lines.append(f"PDH / PDL: {lv.get('pdh')} / {lv.get('pdl')}")
    sts = tr.get("stats") or {}
    lines.append(f"Closed: {sts.get('trades', 0)} · {sts.get('win_rate', 0)}% win · "
                 f"{float(sts.get('total_r') or 0):+.2f}R · {float(sts.get('profit') or 0):+.2f}")
    return "\n".join(lines)


def trades_text(tr: dict, n: int = 10) -> str:
    rows = (tr.get("trades") or [])[:n]
    if not rows:
        return "No closed trades yet."
    out = [f"🧾 Last {len(rows)} closed trades"]
    for t in rows:
        out.append(f"{str(t.get('ts', ''))[:16].replace('T', ' ')} {str(t.get('direction', '')).upper()} "
                   f"{float(t.get('r') or 0):+.2f}R {float(t.get('profit') or 0):+.2f}")
    return "\n".join(out)


def _fetch_factory(s):
    def fetch():
        try:
            st = requests.get(f"{DASHBOARD}/api/state", timeout=8).json()
            tr = requests.get(f"{DASHBOARD}/api/trades", timeout=8).json()
            return st, tr
        except requests.RequestException:
            from dashboard.app import create_app          # journal-only fallback, no MT5 calls
            c = create_app(s, use_mt5=False).test_client()
            return c.get("/api/state").get_json(), c.get("/api/trades").get_json()
    return fetch


class CommandPoller:
    def __init__(self, s, reply=None, fetch=None, get=None, post=None):
        self.s = s
        self._base = f"https://api.telegram.org/bot{s.TELEGRAM_BOT_TOKEN}"
        self._get, self._post = get or requests.get, post or requests.post
        self.reply = reply or self._send
        self.fetch = fetch or _fetch_factory(s)
        self._offset = None

    def _send(self, chat_id, text):
        self._post(f"{self._base}/sendMessage", json={"chat_id": chat_id, "text": text[:4000]}, timeout=10)

    def handle(self, update: dict) -> None:
        msg = update.get("message") or {}
        chat = str((msg.get("chat") or {}).get("id", ""))
        if chat != str(self.s.TELEGRAM_CHAT_ID):
            return                                    # not the trader: ignore silently
        cmd = str(msg.get("text", "")).strip().split()[0:1]
        cmd = cmd[0].split("@")[0].lower() if cmd else ""
        try:
            if cmd == "/status":
                st, tr = self.fetch()
                text = status_text(st, tr, self.s)
            elif cmd == "/trades":
                text = trades_text(self.fetch()[1])
            elif cmd in ("/help", "/start"):
                text = HELP
            else:
                text = "I'm read-only and only know a few commands.\n\n" + HELP
        except Exception:  # noqa: BLE001
            text = "Couldn't read the bot's data right now. Is the bot/dashboard running?"
        self.reply(chat, text)

    def _poll_once(self):
        params = {"timeout": 25, "allowed_updates": '["message"]'}
        if self._offset is not None:
            params["offset"] = self._offset
        r = self._get(f"{self._base}/getUpdates", params=params, timeout=35).json()
        for u in r.get("result", []):
            self._offset = u["update_id"] + 1
            self.handle(u)

    def run_forever(self):
        try:   # skip commands sent while the bot was off; show the command menu in Telegram
            old = self._get(f"{self._base}/getUpdates", params={"timeout": 0}, timeout=15).json().get("result", [])
            if old:
                self._offset = old[-1]["update_id"] + 1
            self._post(f"{self._base}/setMyCommands", json={"commands": MENU}, timeout=10)
        except Exception:  # noqa: BLE001
            pass
        while True:
            try:
                self._poll_once()
            except Exception:  # noqa: BLE001 - network blips: wait and retry, never crash the bot
                time.sleep(10)


def start(s) -> bool:
    """Start the command listener on a background thread. False when Telegram isn't configured."""
    if not (s.TELEGRAM_BOT_TOKEN and s.TELEGRAM_CHAT_ID):
        return False
    threading.Thread(target=CommandPoller(s).run_forever, daemon=True, name="telegram-commands").start()
    return True

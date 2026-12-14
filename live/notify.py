"""Telegram phone alerts. Send-only: the bot never takes orders from Telegram.

Turn on by putting TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env (see scripts/telegram_setup.py).
Messages go out on a background thread so a slow network never delays the trading loop.
"""
import queue
import threading
import time

import requests

from live import journal

PART = {"both": "SNR1", "zb": "Zone bounce"}
MUTE_SECONDS = 600          # same error text again within 10 min → not re-sent


def _part(e) -> str:
    p = e.get("slot") or e.get("dir")
    return f" [{PART.get(p, p)}]" if p else ""


def _num(v, nd=2) -> str:
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "–"


def format_event(e: dict, s) -> str | None:
    """Journal event → phone message, or None for routine noise (status, day, zone skips)."""
    t, sym = e.get("type"), s.SYMBOL
    d = str(e.get("direction", "")).upper()
    if t == "start":
        mode = "DEMO" if e.get("demo") else "⚠️ REAL MONEY"
        return (f"🟢 {sym} bot started · {s.STRATEGY} · {mode}\n"
                f"Balance {_num(e.get('balance'))} {e.get('currency', '')}")
    if t == "stop":
        return f"⏹ {sym} bot stopped"
    if t == "error":
        return f"⚠️ {sym} bot error: {e.get('msg', '')}"
    if t == "warning":
        return f"⚠️ {sym}: {e.get('msg', '')}"
    if t == "log":
        msg = str(e.get("msg", ""))
        if msg.startswith("skip:"):
            return None
        icon = "📐" if msg.startswith("trendline break") else "🕯" if msg.startswith("engulfing") else "ℹ️"
        return f"{icon} {sym}{_part(e)}: {msg}"
    if t == "placed":
        return (f"📝 {sym}{_part(e)} Order placed: {d} {e.get('lots')} @ {_num(e.get('entry'))}\n"
                f"SL {_num(e.get('stop'))} · TP {_num(e.get('tp1'))} · RR {e.get('rr1', '–')}")
    if t == "filled":
        return (f"✅ {sym}{_part(e)} Filled: {d} {e.get('lots')} @ {_num(e.get('entry'))}\n"
                f"SL {_num(e.get('stop'))} · TP {_num(e.get('tp1'))}")
    if t == "tp1":
        return f"🎯 {sym} TP1 hit: closed {e.get('closed_volume')} lots, stop moved to {_num(e.get('stop_to'))}"
    if t == "closed":
        r = float(e.get("r") or 0)
        icon = "💰" if r > 0 else "🔻" if r < 0 else "➖"
        return f"{icon} {sym}{_part(e)} Closed {d}: {r:+.2f}R · {float(e.get('profit') or 0):+.2f}"
    if t == "cancelled":
        return f"❌ {sym} Order cancelled: {e.get('reason', '')}"
    if t == "skip":
        return f"⏭ {sym} Trade skipped: {e.get('reason', '')}"
    if t == "recover":
        return f"♻️ {sym}: {e.get('msg', '')}"
    return None


class Telegram:
    def __init__(self, token: str, chat_id: str, post=None, retry_wait: float = 5.0):
        self._url = f"https://api.telegram.org/bot{token}/sendMessage"
        self._token, self._chat = token, str(chat_id)
        self._post = post or requests.post
        self._retry_wait = retry_wait
        self._q: queue.Queue = queue.Queue()
        self._muted: dict[str, float] = {}
        self._listener = None
        threading.Thread(target=self._worker, daemon=True, name="telegram").start()

    def send(self, text: str, key: str | None = None) -> None:
        if key:
            now = time.monotonic()
            if now - self._muted.get(key, -MUTE_SECONDS - 1) < MUTE_SECONDS:
                return
            self._muted[key] = now
        self._q.put(text[:4000])            # Telegram's limit is 4096 chars

    def flush(self, timeout: float = 5.0) -> None:
        """Wait (up to timeout) for queued messages, e.g. the 'stopped' alert on Ctrl+C."""
        end = time.monotonic() + timeout
        while self._q.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.05)

    def _worker(self):
        while True:
            text = self._q.get()
            try:
                for attempt in (1, 2):
                    try:
                        r = self._post(self._url, json={"chat_id": self._chat, "text": text,
                                                         "disable_web_page_preview": True}, timeout=10)
                        if r is not None and getattr(r, "status_code", 200) >= 400:
                            raise RuntimeError(f"HTTP {r.status_code}")
                        break
                    except Exception as e:  # noqa: BLE001
                        if attempt == 2:
                            # never print the token (it sits in the URL requests puts in its errors)
                            print("Telegram alert failed:", str(e).replace(self._token, "<token>")[:200], flush=True)
                        else:
                            time.sleep(self._retry_wait)
            finally:
                self._q.task_done()

    def detach(self) -> None:
        if self._listener:
            journal.unsubscribe(self._listener)
            self._listener = None


def attach(s, post=None) -> Telegram | None:
    """Send journal events to Telegram. Returns None (alerts off) when token or chat id is missing."""
    if not (s.TELEGRAM_BOT_TOKEN and s.TELEGRAM_CHAT_ID):
        return None
    tg = Telegram(s.TELEGRAM_BOT_TOKEN, s.TELEGRAM_CHAT_ID, post=post)

    def on_event(_s, e):
        text = format_event(e, s)
        if text:
            tg.send(text, key=f"error:{e.get('msg')}" if e.get("type") == "error" else None)

    tg._listener = on_event
    journal.subscribe(on_event)
    return tg

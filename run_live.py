"""Run the bot on the MT5 account currently logged in (demo only unless ALLOW_LIVE).

  .venv\Scripts\python.exe run_live.py
"""
import sys

from config import load
from live.engine import run
from live.lock import AlreadyRunning, keep_awake, single_instance
from live.notify import attach
from live.telegram_commands import start as start_commands

if __name__ == "__main__":
    try:
        lock = single_instance()          # held for the life of the process
    except AlreadyRunning:
        print("The bot is already running in another window - not starting a second copy.")
        sys.exit(1)
    keep_awake(True)                      # stop Windows sleeping while the bot runs
    s = load()
    tg = attach(s)                        # Telegram alerts if .env has the token + chat id
    print("Telegram alerts:", "on" if tg else "off (no TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID in .env)")
    if tg and start_commands(s):          # read-only /status /trades /help from your chat only
        print("Telegram commands: on (/status /trades /help)")
    try:
        run(s)
    except KeyboardInterrupt:
        print("stopped")
    finally:
        if tg:
            tg.flush(5)                   # let the "bot stopped" alert go out

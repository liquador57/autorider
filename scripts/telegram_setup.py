"""Find your Telegram chat id and send a test alert.

1. In Telegram, message @BotFather → /newbot → copy the token into .env as TELEGRAM_BOT_TOKEN=...
2. Open your new bot in Telegram and send it any message (e.g. "hi").
3. Run:  .venv\Scripts\python.exe scripts\telegram_setup.py
   It prints your chat id → put it in .env as TELEGRAM_CHAT_ID=...
4. Run it again: it sends a test message to your phone.
"""
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load  # noqa: E402


def main():
    s = load()
    tok = s.TELEGRAM_BOT_TOKEN
    if not tok:
        print("No TELEGRAM_BOT_TOKEN in .env yet. Step 1: get one from @BotFather.")
        return
    base = f"https://api.telegram.org/bot{tok}"
    try:
        me = requests.get(f"{base}/getMe", timeout=10).json()
    except requests.RequestException as e:
        print("Could not reach Telegram:", type(e).__name__)
        return
    if not me.get("ok"):
        print("Telegram rejected the token - check TELEGRAM_BOT_TOKEN in .env.")
        return
    print(f"Bot OK: @{me['result']['username']}")
    if not s.TELEGRAM_CHAT_ID:
        ups = requests.get(f"{base}/getUpdates", timeout=10).json().get("result", [])
        chats = {u["message"]["chat"]["id"]: u["message"]["chat"].get("first_name", "")
                 for u in ups if "message" in u}
        if not chats:
            print("No messages yet. Step 2: send your bot any message in Telegram, then run this again.")
            return
        for cid, name in chats.items():
            print(f"Chat id: {cid}  ({name})  -> put TELEGRAM_CHAT_ID={cid} in .env, then run this again")
        return
    r = requests.post(f"{base}/sendMessage", json={"chat_id": s.TELEGRAM_CHAT_ID,
                      "text": f"✅ {s.SYMBOL} bot alerts are set up. You'll get trades, setups and errors here."},
                      timeout=10).json()
    print("Test message sent - check your phone." if r.get("ok") else f"Send failed: {r.get('description')}")


if __name__ == "__main__":
    main()

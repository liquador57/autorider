from config import load
from live.telegram_commands import CommandPoller, status_text, trades_text

STATE = {"bot": {"state": "running", "since": "2026-11-20T16:16:11"}, "bias": "n/a",
         "machines": {"both": "broken", "zb": "watch"},
         "levels": {"pdh": 3758.36, "pdl": 3619.9},
         "account": {"balance": 972.84, "equity": 980.1, "currency": "USD", "demo": True,
                     "open_trades": [{"type": "long", "volume": 0.02, "price_open": 3533.93, "sl": 3520.5,
                                      "tp": 3556.36, "profit": 7.26}]}}
TRADES = {"trades": [{"ts": "2026-11-20T13:13:00", "direction": "long", "r": -1.01, "profit": -27.16}],
          "stats": {"trades": 1, "wins": 0, "win_rate": 0.0, "total_r": -1.01, "profit": -27.16}}


def test_status_text_has_the_key_facts():
    t = status_text(STATE, TRADES, load())
    for want in ("DEMO", "running", "972.84", "980.10", "SNR1: broken", "Zone bounce: watch",
                 "LONG 0.02 @ 3533.93", "+7.26", "-1.01R"):
        assert want in t, want


def test_status_text_without_mt5():
    t = status_text({**STATE, "account": None}, TRADES, load())
    assert "MT5 not connected" in t


def test_trades_text_lists_recent_and_handles_none():
    assert "-1.01R" in trades_text(TRADES)
    assert "No closed trades" in trades_text({"trades": [], "stats": TRADES["stats"]})


def _poller(sent, chat="42"):
    s = load(TELEGRAM_BOT_TOKEN="t", TELEGRAM_CHAT_ID=chat)
    return CommandPoller(s, reply=lambda chat_id, text: sent.append((chat_id, text)),
                         fetch=lambda: (STATE, TRADES))


def test_only_the_owner_chat_gets_answers():
    sent = []
    p = _poller(sent)
    p.handle({"update_id": 1, "message": {"chat": {"id": 999}, "text": "/status"}})
    assert sent == []
    p.handle({"update_id": 2, "message": {"chat": {"id": 42}, "text": "/status"}})
    assert len(sent) == 1 and sent[0][0] == "42" and "972.84" in sent[0][1]


def test_commands_and_unknown_text():
    sent = []
    p = _poller(sent)
    for text in ("/trades", "/help", "/status@MyBot", "buy now"):
        p.handle({"update_id": 3, "message": {"chat": {"id": 42}, "text": text}})
    assert "-1.01R" in sent[0][1]
    assert "/status" in sent[1][1]
    assert "972.84" in sent[2][1]
    assert "read-only" in sent[3][1].lower()      # never trades from chat


def test_fetch_failure_gives_a_clear_reply():
    sent = []
    s = load(TELEGRAM_BOT_TOKEN="t", TELEGRAM_CHAT_ID="42")

    def boom():
        raise RuntimeError("down")
    p = CommandPoller(s, reply=lambda c, t: sent.append(t), fetch=boom)
    p.handle({"update_id": 4, "message": {"chat": {"id": 42}, "text": "/status"}})
    assert "couldn't read" in sent[0].lower()

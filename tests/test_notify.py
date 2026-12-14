from config import load
from live import journal
from live.notify import Telegram, attach, format_event


def s_():
    return load(STRATEGY="snr1.1")


def test_trade_events_are_formatted():
    s = s_()
    assert "Order placed" in format_event({"type": "placed", "slot": "both", "direction": "long", "entry": 3533.93,
                                           "stop": 3520.5, "tp1": 3556.36, "lots": 0.02, "rr1": 1.67}, s)
    msg = format_event({"type": "closed", "slot": "zb", "direction": "short", "profit": -27.16, "r": -1.01}, s)
    assert "-1.01R" in msg and "-27.16" in msg and "Zone bounce" in msg
    assert "Filled" in format_event({"type": "filled", "slot": "both", "direction": "long", "entry": 1, "stop": 0,
                                     "tp1": 2, "lots": 0.02}, s)
    assert "SNR1" in format_event({"type": "log", "dir": "both",
                                   "msg": "trendline break (uptrend) at 3572.02, line 3577.18 -> watch for short"}, s)


def test_noise_is_not_sent():
    s = s_()
    for e in ({"type": "status", "machines": {}}, {"type": "day", "bias": "n/a"},
              {"type": "log", "dir": "zb", "msg": "skip: no_zone"}):
        assert format_event(e, s) is None


def test_start_shows_demo_or_real():
    s = s_()
    assert "DEMO" in format_event({"type": "start", "demo": True, "account": 1, "balance": 972.84, "currency": "USD"}, s)
    assert "REAL" in format_event({"type": "start", "demo": False, "account": 1, "balance": 1, "currency": "USD"}, s)


def test_sender_posts_and_never_leaks_token_on_failure(capsys):
    sent = []
    tg = Telegram("123:SECRET", "42", post=lambda url, json, timeout: sent.append((url, json)))
    tg.send("hello"); tg.flush(2)
    assert sent and sent[0][1] == {"chat_id": "42", "text": "hello", "disable_web_page_preview": True}

    def boom(url, json, timeout):
        raise RuntimeError(f"connection failed for {url}")
    tg = Telegram("123:SECRET", "42", post=boom, retry_wait=0)
    tg.send("x"); tg.flush(2)
    assert "SECRET" not in capsys.readouterr().out


def test_repeated_errors_are_muted():
    sent = []
    tg = Telegram("t", "42", post=lambda url, json, timeout: sent.append(json["text"]))
    for _ in range(3):
        tg.send("same error", key="error:same")
    tg.flush(2)
    assert len(sent) == 1


def test_attach_needs_token_and_chat(tmp_path):
    assert attach(load(DATA_DIR=tmp_path)) is None


def test_attach_sends_journal_events(tmp_path):
    sent = []
    s = load(DATA_DIR=tmp_path, STRATEGY="snr1.1", TELEGRAM_BOT_TOKEN="t", TELEGRAM_CHAT_ID="42")
    tg = attach(s, post=lambda url, json, timeout: sent.append(json["text"]))
    try:
        journal.append(s, {"type": "status", "machines": {}})
        journal.append(s, {"type": "closed", "slot": "both", "direction": "long", "profit": 108.0, "r": 6.0})
        tg.flush(2)
    finally:
        tg.detach()
    assert len(sent) == 1 and "+6.00R" in sent[0] and "+108.00" in sent[0]
    journal.append(s, {"type": "stop"})          # detached: nothing more is sent
    assert len(sent) == 1

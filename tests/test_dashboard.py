from config import load
from live import journal
from dashboard.app import create_app


def test_state_endpoint_without_mt5(tmp_path):
    s = load(DATA_DIR=tmp_path)
    journal.append(s, {"type": "day", "day": "2026-11-17", "bias": "Bullish", "pdh": 2420.0, "pdl": 2400.0})
    journal.append(s, {"type": "closed", "direction": "long", "profit": 108.0, "r": 6.0})
    client = create_app(s, use_mt5=False).test_client()
    st = client.get("/api/state").get_json()
    assert st["account"] is None
    assert st["bias"] == "Bullish" and st["levels"] == {"pdh": 2420.0, "pdl": 2400.0}
    trades = client.get("/api/trades").get_json()
    assert trades["stats"] == {"trades": 1, "wins": 1, "win_rate": 100.0, "total_r": 6.0, "profit": 108.0}


def test_state_reports_bot_lifecycle(tmp_path):
    s = load(DATA_DIR=tmp_path)
    client = create_app(s, use_mt5=False).test_client()
    assert client.get("/api/state").get_json()["bot"]["state"] == "unknown"
    journal.append(s, {"type": "start", "account": 1, "server": "x"})
    journal.append(s, {"type": "log", "msg": "hi"})
    bot = client.get("/api/state").get_json()["bot"]
    assert bot["state"] == "running" and bot["since"] and bot["last_event"]
    journal.append(s, {"type": "stop"})
    assert client.get("/api/state").get_json()["bot"]["state"] == "stopped"


def test_index_has_fit_to_screen_layout(tmp_path):
    html = create_app(load(DATA_DIR=tmp_path), use_mt5=False).test_client().get("/").data.decode()
    assert 'id="events"' in html and 'id="trades"' in html and 'id="chart"' in html
    assert html.count('role="separator"') == 2 and 'id="resetLayout"' in html
    assert 'id="zoneOn"' in html and 'id="zoneOp"' in html


def test_index_page_serves(tmp_path):
    client = create_app(load(DATA_DIR=tmp_path), use_mt5=False).test_client()
    r = client.get("/")
    assert r.status_code == 200 and b"XAUUSD" in r.data


def test_bars_without_mt5_is_empty(tmp_path):
    client = create_app(load(DATA_DIR=tmp_path), use_mt5=False).test_client()
    assert client.get("/api/bars").get_json() == []


def test_gemini_endpoint_reports_state_without_key_text(tmp_path):
    from dashboard.keycheck import KeyChecker
    s = load(DATA_DIR=tmp_path, GEMINI_API_KEY="secret-key-123")
    app = create_app(s, use_mt5=False, key_checker=KeyChecker(lambda k: (True, 200)), settings_loader=lambda: s)
    r = app.test_client().get("/api/gemini")
    body = r.get_json()
    assert body["state"] == "idle"
    assert b"secret-key-123" not in r.data


def _m5(prices):
    import pandas as pd
    idx = pd.date_range("2026-11-18 00:00", periods=len(prices), freq="5min")
    return pd.DataFrame({"open": prices, "high": [p + 1 for p in prices], "low": [p - 1 for p in prices],
                         "close": prices, "spread": 0.3}, index=idx)


def test_overlay_draws_uptrend_line_and_zones():
    from dashboard.overlay import snr1_overlay
    # zig-zag up: higher highs and higher lows
    leg = [0, 2, 4, 6, 8, 6, 4]
    prices = [2000.0 + 3 * k + v for k in range(10) for v in leg]
    ov = snr1_overlay(_m5(prices), load())
    assert ov["trend"] == "up" and not ov["locked"]
    assert len(ov["line"]) > 2 and len(ov["anchors"]) == 2
    times = [p["time"] for p in ov["line"]]
    assert times == sorted(times)


def test_overlay_uses_locked_line():
    from dashboard.overlay import snr1_overlay
    df = _m5([2000.0 + (i % 7) for i in range(60)])
    locked = {"side": "short", "t0": str(df.index[5]), "p0": 1990.0, "t1": str(df.index[15]), "p1": 2000.0}
    ov = snr1_overlay(df, load(), locked)
    assert ov["locked"] and ov["side"] == "short"
    assert ov["line"][0]["value"] == 1990.0 and ov["line"][10]["value"] == 2000.0


def test_overlay_endpoint_off_for_sweep_strategy(tmp_path):
    client = create_app(load(DATA_DIR=tmp_path, STRATEGY="liquidity_sweep"), use_mt5=False).test_client()
    assert client.get("/api/overlay").get_json() is None


def test_setups_endpoint_without_mt5(tmp_path):
    client = create_app(load(DATA_DIR=tmp_path, STRATEGY="snr1.1"), use_mt5=False).test_client()
    r = client.get("/api/setups")
    assert r.status_code == 200 and r.get_json() == {"snr1": None, "zb": None}


def test_index_has_setup_panel_with_both_tabs(tmp_path):
    client = create_app(load(DATA_DIR=tmp_path, STRATEGY="snr1.1"), use_mt5=False).test_client()
    html = client.get("/").data.decode()
    assert 'id="menu"' in html and 'data-tab="snr1"' in html and 'data-tab="zb"' in html


def test_trades_endpoint_tolerates_missing_r_and_profit(tmp_path):
    s = load(DATA_DIR=tmp_path)
    journal.append(s, {"type": "closed", "direction": "long", "r": None, "profit": None})
    r = create_app(s, use_mt5=False).test_client().get("/api/trades")
    assert r.status_code == 200 and r.get_json()["stats"]["trades"] == 1


def test_bot_down_when_journal_says_running_but_process_gone(tmp_path):
    s = load(DATA_DIR=tmp_path, STRATEGY="snr1")
    up = {"v": True}
    client = create_app(s, use_mt5=False, bot_probe=lambda: up["v"]).test_client()
    journal.append(s, {"type": "start"})
    journal.append(s, {"type": "status", "machines": {"both": "broken"},
                       "line": {"side": "short", "t0": "2026-11-24 08:35:00", "p0": 1.0, "t1": "2026-11-24 09:30:00", "p1": 2.0}})
    st = client.get("/api/state").get_json()
    assert st["bot"]["state"] == "running" and st["machines"] == {"both": "broken"}
    up["v"] = False
    st = client.get("/api/state").get_json()
    assert st["bot"]["state"] == "down" and st["machines"] == {}
    up["v"] = None                                    # can't tell: trust the journal
    assert client.get("/api/state").get_json()["bot"]["state"] == "running"
    journal.append(s, {"type": "stop"})
    up["v"] = False
    assert client.get("/api/state").get_json()["bot"]["state"] == "stopped"


def test_bot_listening_parses_netstat(monkeypatch):
    import subprocess
    from types import SimpleNamespace

    from dashboard.app import bot_listening
    out = "\n".join(["  TCP    127.0.0.1:47217        0.0.0.0:0              LISTENING       123",
                     "  TCP    127.0.0.1:50000        127.0.0.1:47217        TIME_WAIT       0"])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=out))
    assert bot_listening(47217) is True
    assert bot_listening(47218) is False

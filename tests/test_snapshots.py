import pandas as pd

from config import load
from dashboard.app import create_app
from dashboard.snapshots import pair_trades, render, shot_path
from live import journal

LINE = {"side": "short", "t0": "2026-11-23 02:40:00", "p0": 3568.0, "t1": "2026-11-23 09:00:00", "p1": 3620.0}


def _events():
    return [
        {"type": "start"},
        {"type": "status", "line": LINE},
        {"type": "filled", "slot": "main", "ticket": 11, "direction": "short", "entry": 3622.5, "stop": 3627.6,
         "tp1": 3613.2, "tp2": 3605.9},
        {"type": "filled", "slot": "zb", "ticket": 12, "direction": "short", "entry": 3579.9, "stop": 3586.8,
         "tp1": 3532.5, "tp2": None},
        {"type": "closed", "slot": "zb", "direction": "short", "profit": -7.1, "r": -1.0},
        {"type": "closed", "slot": "main", "direction": "short", "profit": -25.4, "r": -1.0},
        {"type": "filled", "slot": "main", "ticket": 13, "direction": "long", "entry": 1, "stop": 0, "tp1": 2},
    ]


def test_pair_trades_by_slot_with_locked_line():
    p = {x["ticket"]: x for x in pair_trades(_events())}
    assert p[11]["closed"]["profit"] == -25.4 and p[12]["closed"]["profit"] == -7.1
    assert p[11]["line"] == LINE and p[12]["line"] is None       # zone bounce has no trendline
    assert p[13]["closed"] is None


def test_trades_endpoint_adds_ticket_and_shot_served_from_cache(tmp_path):
    s = load(DATA_DIR=tmp_path)
    for e in _events():
        journal.append(s, e)
    client = create_app(s, use_mt5=False).test_client()
    tickets = [t["ticket"] for t in client.get("/api/trades").get_json()["trades"]]
    assert tickets == [11, 12]                                   # newest first
    assert client.get("/api/shot/11/exit.png").status_code == 404   # not rendered, no MT5
    assert client.get("/api/shot/11/bogus.png").status_code == 404
    shot_path(s, 11, "exit").parent.mkdir(parents=True)
    shot_path(s, 11, "exit").write_bytes(b"\x89PNG fake")
    r = client.get("/api/shot/11/exit.png")
    assert r.status_code == 200 and r.mimetype == "image/png"


def test_render_writes_png(tmp_path):
    idx = pd.date_range("2026-11-23 07:00", periods=30, freq="5min")
    df = pd.DataFrame({"open": 3620.0, "high": 3623.0, "low": 3618.0, "close": 3621.0}, index=idx)
    tr = {"ticket": 11, "direction": "short", "entry_time": idx[10], "entry": 3622.5, "stop": 3627.6,
          "tp1": 3613.2, "tp2": 3605.9, "exits": [(idx[20], 3627.6, 0.05)], "r": -1.0, "profit": -25.4}
    ov = {"zones": [{"top": 3610, "bottom": 3605, "touches": 3}],
          "line": [{"time": int(t.timestamp()), "value": 3615.0} for t in idx]}
    for kind in ("entry", "exit"):
        p = render(df, tr, kind, tmp_path / f"{kind}.png", ov)
        assert p.read_bytes()[:4] == b"\x89PNG"


def test_pair_trades_forgets_unlocked_line():
    ev = [{"type": "status", "line": LINE}, {"type": "status", "line": None},
          {"type": "filled", "slot": "main", "ticket": 21, "direction": "long", "entry": 1, "stop": 0, "tp1": 2}]
    assert pair_trades(ev)[0]["line"] is None


def test_save_finished_only_closed_without_exit_and_gives_up(tmp_path, monkeypatch):
    import dashboard.snapshots as snap
    s = load(DATA_DIR=tmp_path)
    ev = [{"type": "filled", "ticket": 1, "slot": "main"}, {"type": "closed", "slot": "main", "r": 1.0},
          {"type": "filled", "ticket": 2, "slot": "main"}, {"type": "closed", "slot": "main", "r": -1.0},
          {"type": "filled", "ticket": 3, "slot": "main"}]                  # 3 still open
    shot_path(s, 2, "exit").parent.mkdir(parents=True)
    shot_path(s, 2, "exit").write_bytes(b"x")                              # 2 already saved
    calls = []

    def fake(s_, t, pair, mt5=None):
        calls.append(t)
        if t == 3:
            return {"exit": None, "closed": False}                         # still open in MT5
        if t == 1:
            shot_path(s_, t, "exit").write_bytes(b"png")
            return {"exit": shot_path(s_, t, "exit"), "closed": True}
        return {"exit": None, "closed": True}
    monkeypatch.setattr(snap, "make_shots", fake)
    tries = {}
    for _ in range(7):
        assert snap.save_finished(s, ev, tries=tries) in ([1], [])
    assert calls.count(1) == 1 and calls.count(3) == 7 and 3 not in tries  # open trade: no penalty
    ev[0]["ticket"] = 9                                                     # MT5 can't build #9
    ev[1:2] = [{"type": "closed", "slot": "main"}]
    tries = {}
    for _ in range(7):
        snap.save_finished(s, ev[:2], tries=tries, max_tries=5)
    assert tries == {9: 5}


class _Deal:
    def __init__(self, entry, type_, time, price, volume, profit=0.0):
        self.entry, self.type, self.time, self.price, self.volume = entry, type_, time, price, volume
        self.profit, self.swap, self.commission = profit, 0.0, 0.0


class _FakeMT5:
    DEAL_ENTRY_IN, DEAL_ENTRY_OUT, DEAL_ENTRY_OUT_BY, DEAL_TYPE_BUY, DEAL_TYPE_SELL = 0, 1, 3, 0, 1
    TIMEFRAME_M5 = 5

    def __init__(self, deals):
        self.deals = deals

    def history_deals_get(self, position):
        return self.deals

    def symbol_info(self, sym):
        from types import SimpleNamespace
        return SimpleNamespace(point=0.01)

    def copy_rates_range(self, sym, tf, a, b):
        import numpy as np
        t0 = int(pd.Timestamp("2026-11-24 08:00").timestamp())
        n = 200
        px = 3600 + np.cumsum(np.r_[0, np.sin(np.arange(n - 1) / 5)])
        dt = [("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"), ("close", "f8"),
              ("tick_volume", "i8"), ("spread", "i4"), ("real_volume", "i8")]
        return np.array([(t0 + 300 * i, p, p + 1, p - 1, p, 1, 30, 0) for i, p in enumerate(px)], dtype=dt)


def test_make_shots_exit_chart_when_mt5_says_closed_without_journal_close(tmp_path):
    from dashboard.snapshots import make_shots
    s = load(DATA_DIR=tmp_path, STRATEGY="liquidity_sweep")
    t_in = int(pd.Timestamp("2026-11-24 10:00").timestamp())
    pair = {"ticket": 5, "slot": "main", "closed": None, "line": None,
            "filled": {"stop": 3590.0, "tp1": 3620.0, "tp2": None}}
    open_mt5 = _FakeMT5([_Deal(0, 0, t_in, 3600.0, 0.03)])
    res = make_shots(s, 5, pair, mt5=open_mt5)
    assert res["closed"] is False and res["entry"] is not None and res["exit"] is None
    half = _FakeMT5([_Deal(0, 0, t_in, 3600.0, 0.03), _Deal(1, 1, t_in + 900, 3620.0, 0.01, 6.0)])
    assert make_shots(s, 5, pair, mt5=half)["closed"] is False                 # TP1 partial only
    done = _FakeMT5([_Deal(0, 0, t_in, 3600.0, 0.03), _Deal(1, 1, t_in + 900, 3620.0, 0.01, 6.0),
                     _Deal(1, 1, t_in + 3600, 3600.0, 0.02, 0.0)])
    res = make_shots(s, 5, pair, mt5=done)
    assert res["closed"] is True and res["exit"] is not None and res["exit"].stat().st_size > 1000

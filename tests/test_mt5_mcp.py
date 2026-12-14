import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

import mt5_mcp.server as srv

RATES = np.array([(1794920400, 4100.0, 4105.5, 4098.2, 4103.1, 0, 35, 0),
                  (1794920460, 4103.1, 4104.0, 4101.0, 4102.0, 0, 30, 0)],
                 dtype=[("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"), ("close", "f8"),
                        ("tick_volume", "i8"), ("spread", "i4"), ("real_volume", "i8")])


@pytest.fixture
def fake(monkeypatch):
    f = SimpleNamespace(
        initialize=lambda: True,
        TIMEFRAME_M1=1, TIMEFRAME_M5=5, TIMEFRAME_M15=15, TIMEFRAME_M30=30,
        TIMEFRAME_H1=16385, TIMEFRAME_H4=16388, TIMEFRAME_D1=16408,
        symbol_info=lambda s: SimpleNamespace(point=0.01, visible=True) if s == "XAUUSD" else None,
        symbol_select=lambda s, v: True,
        copy_rates_from_pos=lambda s, tf, a, n: RATES[-n:],
    )
    monkeypatch.setattr(srv, "_mt5", lambda: f)
    return f


def test_get_candles_rows(fake):
    rows = srv.get_candles("M1", 2, "XAUUSD")
    assert rows[0] == {"time": "2026-11-17 13:00:00", "open": 4100.0, "high": 4105.5, "low": 4098.2,
                       "close": 4103.1, "spread": 0.35}
    assert len(rows) == 2


def test_bad_timeframe_rejected(fake):
    with pytest.raises(ValueError, match="timeframe"):
        srv.get_candles("M2", 10, "XAUUSD")


def test_count_capped(fake):
    with pytest.raises(ValueError, match="count"):
        srv.get_candles("M1", 5001, "XAUUSD")


def test_unknown_symbol(fake):
    with pytest.raises(ValueError, match="not found"):
        srv.get_candles("M1", 2, "NOPE")


def test_only_read_tools_exposed():
    tools = asyncio.run(srv.mcp.list_tools())
    names = {t.name for t in tools}
    assert names == {"account_info", "symbol_info", "get_candles", "previous_day_levels", "positions"}
    assert not any(w in n for n in names for w in ("order", "buy", "sell", "close", "trade", "modify"))

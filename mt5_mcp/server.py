"""Read-only MetaTrader 5 MCP server for this project.

Exposes candles, prices, account info, previous-day levels and open positions
from the MT5 terminal that is open and logged in on this PC. It has NO tool
that places, modifies or closes orders: it can only look.

Run by Claude Code via .mcp.json:  .venv/Scripts/python.exe mt5_mcp/server.py
Times are broker server time (HFM: UTC+2 in northern winter, UTC+3 in summer).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.types import ToolAnnotations  # noqa: E402

from core.levels import previous_day_levels as _pdl  # noqa: E402

DEFAULT_SYMBOL = "XAUUSD"
TIMEFRAMES = ("M1", "M5", "M15", "M30", "H1", "H4", "D1")
MAX_COUNT = 5000
READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)

mcp = MCPServer(
    name="mt5",
    instructions="Read-only access to the trader's MetaTrader 5 terminal (HFM demo). "
                 "Candle times are broker server time. This server cannot trade.",
)


def _mt5():
    import MetaTrader5 as mt5
    return mt5


def _ready(symbol: str):
    mt5 = _mt5()
    if not mt5.initialize():
        raise RuntimeError("MT5 terminal not reachable - open MetaTrader 5 and log in.")
    info = mt5.symbol_info(symbol)
    if info is None:
        raise ValueError(f"symbol {symbol!r} not found on this account")
    if not info.visible:
        mt5.symbol_select(symbol, True)
    return mt5, info


@mcp.tool(annotations=READ_ONLY)
def get_candles(timeframe: str = "M15", count: int = 100, symbol: str = DEFAULT_SYMBOL) -> list[dict]:
    """Latest `count` candles (oldest first) for a timeframe: M1, M5, M15, M30, H1, H4 or D1.
    The last candle may still be forming. Spread is in price units (dollars for gold)."""
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"timeframe must be one of {TIMEFRAMES}")
    if not 1 <= count <= MAX_COUNT:
        raise ValueError(f"count must be between 1 and {MAX_COUNT}")
    mt5, info = _ready(symbol)
    rates = mt5.copy_rates_from_pos(symbol, getattr(mt5, f"TIMEFRAME_{timeframe}"), 0, count)
    if rates is None:
        return []
    return [{"time": str(pd.Timestamp(int(r["time"]), unit="s")), "open": float(r["open"]),
             "high": float(r["high"]), "low": float(r["low"]), "close": float(r["close"]),
             "spread": round(float(r["spread"]) * info.point, 5)} for r in rates]


@mcp.tool(annotations=READ_ONLY)
def symbol_info(symbol: str = DEFAULT_SYMBOL) -> dict:
    """Current bid/ask/spread and contract details for a symbol."""
    mt5, info = _ready(symbol)
    tick = mt5.symbol_info_tick(symbol)
    return {"symbol": symbol, "bid": tick.bid, "ask": tick.ask, "spread": round(tick.ask - tick.bid, 5),
            "server_time": str(pd.Timestamp(tick.time, unit="s")), "digits": info.digits,
            "contract_size": info.trade_contract_size, "volume_min": info.volume_min,
            "volume_step": info.volume_step, "tick_value": info.trade_tick_value}


@mcp.tool(annotations=READ_ONLY)
def account_info() -> dict:
    """Logged-in account: number, server, demo or real, currency, balance, equity, margin."""
    mt5 = _mt5()
    if not mt5.initialize():
        raise RuntimeError("MT5 terminal not reachable - open MetaTrader 5 and log in.")
    a = mt5.account_info()
    if a is None:
        raise RuntimeError("MT5 is open but not logged in.")
    return {"login": a.login, "server": a.server, "demo": a.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO,
            "currency": a.currency, "balance": a.balance, "equity": a.equity, "margin_free": a.margin_free,
            "leverage": a.leverage}


@mcp.tool(annotations=READ_ONLY)
def previous_day_levels(symbol: str = DEFAULT_SYMBOL) -> dict:
    """Previous broker-day high and low (PDH/PDL) - the levels the strategy watches for sweeps."""
    rows = get_candles("D1", 10, symbol)
    d1 = pd.DataFrame(rows).assign(time=lambda d: pd.to_datetime(d["time"])).set_index("time")
    today = d1.index[-1]
    lv = _pdl(d1, today)
    return {"today": str(today.date()), "previous_day": str(lv.day), "pdh": lv.pdh, "pdl": lv.pdl}


@mcp.tool(annotations=READ_ONLY)
def positions(symbol: str = DEFAULT_SYMBOL) -> list[dict]:
    """Open positions on the symbol (bot and manual). Read-only."""
    mt5, _ = _ready(symbol)
    out = []
    for p in mt5.positions_get(symbol=symbol) or []:
        out.append({"ticket": p.ticket, "type": "long" if p.type == mt5.POSITION_TYPE_BUY else "short",
                    "volume": p.volume, "price_open": p.price_open, "sl": p.sl, "tp": p.tp,
                    "profit": p.profit, "by_bot": p.magic == 171117, "opened": str(pd.Timestamp(p.time, unit="s"))})
    return out


if __name__ == "__main__":
    mcp.run("stdio")

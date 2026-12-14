"""Price history and symbol info from the MetaTrader 5 terminal (HFM).

All frames: naive DatetimeIndex in broker server time, columns
open high low close spread (spread in price units, e.g. 0.30 = 30 cents).
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from core.risk import SymbolSpec

AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "spread": "max"}


def resample(m1: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = m1.resample(rule, label="left", closed="left").agg(AGG)
    return out.dropna(subset=["open"])


# ---------------------------------------------------------------- MT5 access
def _mt5():
    import MetaTrader5 as mt5
    return mt5


def connect(s) -> tuple[SymbolSpec, dict]:
    mt5 = _mt5()
    if not mt5.initialize():
        raise RuntimeError(f"MT5 terminal not reachable ({mt5.last_error()}). "
                           "Open MetaTrader 5 and log into your HFM demo account.")
    acc = mt5.account_info()
    if acc is None:
        raise RuntimeError("MT5 is open but not logged in. Log into your HFM demo account.")
    info = mt5.symbol_info(s.SYMBOL)
    if info is None:
        close = [x.name for x in (mt5.symbols_get() or []) if "XAU" in x.name or "GOLD" in x.name.upper()]
        raise RuntimeError(f"Symbol {s.SYMBOL!r} not found. Gold symbols on this account: {close}. "
                           "Set MT5_SYMBOL in .env.")
    if not info.visible:
        mt5.symbol_select(s.SYMBOL, True)
    spec = SymbolSpec(
        contract_size=info.trade_contract_size, tick_size=info.trade_tick_size,
        tick_value=info.trade_tick_value, volume_min=info.volume_min,
        volume_step=info.volume_step, volume_max=info.volume_max, digits=info.digits,
    )
    account = {
        "login": acc.login, "server": acc.server, "currency": acc.currency,
        "balance": acc.balance, "equity": acc.equity, "leverage": acc.leverage,
        "is_demo": acc.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO,
        "point": info.point,
    }
    return spec, account


def _rates_to_df(rates, point: float) -> pd.DataFrame:
    if rates is None or len(rates) == 0:
        return pd.DataFrame(columns=["open", "high", "low", "close", "spread"])
    df = pd.DataFrame(rates)
    df.index = pd.to_datetime(df["time"], unit="s")       # server time, naive
    df["spread"] = df["spread"] * point
    return df[["open", "high", "low", "close", "spread"]].astype(float)


def _fetch(symbol: str, tf, start: datetime, end: datetime, chunk_days: int) -> pd.DataFrame:
    mt5 = _mt5()
    point = mt5.symbol_info(symbol).point
    parts, cur = [], start
    while cur < end:
        nxt = min(cur + timedelta(days=chunk_days), end)
        parts.append(_rates_to_df(mt5.copy_rates_range(symbol, tf, cur, nxt), point))
        cur = nxt
    df = pd.concat(parts) if parts else _rates_to_df(None, point)
    return df[~df.index.duplicated()].sort_index()


def fetch_m1(symbol, start: datetime, end: datetime) -> pd.DataFrame:
    return _fetch(symbol, _mt5().TIMEFRAME_M1, start, end, 30)


def fetch_d1(symbol, start: datetime, end: datetime) -> pd.DataFrame:
    return _fetch(symbol, _mt5().TIMEFRAME_D1, start, end, 365)


def load_or_fetch_m1(s, start: datetime, end: datetime) -> pd.DataFrame:
    path = Path(s.DATA_DIR) / "history" / f"{s.SYMBOL}_M1.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    cached = pd.read_parquet(path) if path.exists() else None
    if cached is not None and len(cached) and cached.index[0] <= pd.Timestamp(start) \
            and cached.index[-1] >= pd.Timestamp(end) - pd.Timedelta(days=3):
        return cached.loc[start:end]
    fresh = fetch_m1(s.SYMBOL, start, end)
    merged = fresh if cached is None else pd.concat([cached, fresh])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    merged.to_parquet(path)
    return merged.loc[start:end]


def verify_server_offset(symbol: str) -> tuple[float, float]:
    """(observed server-UTC hours, expected by the NY+7 rule). Warn if they differ."""
    from core.clock import server_to_kl
    mt5 = _mt5()
    tick = mt5.symbol_info_tick(symbol)
    if tick is not None and tick.time > 0:
        server_now = pd.Timestamp(tick.time, unit="s")
    else:   # first tick after symbol_select can be empty; the latest M1 bar is close enough
        server_now = pd.Timestamp(int(mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, 1)[0]["time"]), unit="s")
    utc_now = pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None)
    observed = round((server_now - utc_now).total_seconds() / 3600 * 2) / 2
    expected_utc = server_to_kl(server_now).tz_convert("UTC").tz_localize(None)
    expected = round((server_now - expected_utc).total_seconds() / 3600 * 2) / 2
    return observed, expected


def fetch_h4(symbol, start: datetime, end: datetime) -> pd.DataFrame:
    return _fetch(symbol, _mt5().TIMEFRAME_H4, start, end, 365)

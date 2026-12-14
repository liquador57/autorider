"""Thin MT5 order wrapper. Every order carries the bot's magic number."""
from core.risk import OrderPlan


def guard_account(account: dict, s) -> None:
    if not account.get("is_demo") and not s.ALLOW_LIVE:
        raise RuntimeError("Refusing to trade: this is a real (non-demo) account and ALLOW_LIVE is False. "
                           "Only the trader may change that setting in config.py.")


def _mt5():
    import MetaTrader5 as mt5
    return mt5


def _check(result, what: str):
    mt5 = _mt5()
    if result is None or result.retcode not in (mt5.TRADE_RETCODE_DONE, mt5.TRADE_RETCODE_PLACED):
        code = None if result is None else (result.retcode, result.comment)
        raise RuntimeError(f"{what} failed: {code or mt5.last_error()}")
    return result


def _filling(symbol):
    mt5 = _mt5()
    mode = mt5.symbol_info(symbol).filling_mode
    if mode & 1:
        return mt5.ORDER_FILLING_FOK
    if mode & 2:
        return mt5.ORDER_FILLING_IOC
    return mt5.ORDER_FILLING_RETURN


def place_limit(plan: OrderPlan, s, broker_tp: float) -> int:
    """Limit order at plan.entry; if price is already through the entry, a market order instead."""
    mt5 = _mt5()
    tick = mt5.symbol_info_tick(s.SYMBOL)
    long = plan.direction == "long"
    through = plan.market or ((tick.ask <= plan.entry) if long else (tick.bid >= plan.entry))
    req = {
        "symbol": s.SYMBOL, "volume": plan.lots, "sl": plan.stop, "tp": broker_tp,
        "magic": s.MAGIC, "comment": "sweepbot", "deviation": 30,
        "type_time": mt5.ORDER_TIME_GTC,
    }
    if through:
        req.update(action=mt5.TRADE_ACTION_DEAL, type=mt5.ORDER_TYPE_BUY if long else mt5.ORDER_TYPE_SELL,
                   price=tick.ask if long else tick.bid, type_filling=_filling(s.SYMBOL))
    else:
        req.update(action=mt5.TRADE_ACTION_PENDING, price=plan.entry,
                   type=mt5.ORDER_TYPE_BUY_LIMIT if long else mt5.ORDER_TYPE_SELL_LIMIT,
                   type_filling=mt5.ORDER_FILLING_RETURN)
    return _check(mt5.order_send(req), "place order").order


def cancel(ticket: int) -> None:
    mt5 = _mt5()
    _check(mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": ticket}), "cancel order")


def positions(s) -> list:
    return [p for p in (_mt5().positions_get(symbol=s.SYMBOL) or []) if p.magic == s.MAGIC]


def orders(s) -> list:
    return [o for o in (_mt5().orders_get(symbol=s.SYMBOL) or []) if o.magic == s.MAGIC]


def partial_close(pos, volume: float, s) -> None:
    mt5 = _mt5()
    tick = mt5.symbol_info_tick(s.SYMBOL)
    long = pos.type == mt5.POSITION_TYPE_BUY
    _check(mt5.order_send({
        "action": mt5.TRADE_ACTION_DEAL, "symbol": s.SYMBOL, "position": pos.ticket, "volume": volume,
        "type": mt5.ORDER_TYPE_SELL if long else mt5.ORDER_TYPE_BUY, "price": tick.bid if long else tick.ask,
        "deviation": 30, "magic": s.MAGIC, "comment": "sweepbot tp1", "type_filling": _filling(s.SYMBOL),
    }), "partial close")


def move_sl(pos, price: float, s) -> None:
    mt5 = _mt5()
    _check(mt5.order_send({"action": mt5.TRADE_ACTION_SLTP, "symbol": s.SYMBOL, "position": pos.ticket,
                           "sl": price, "tp": pos.tp}), "move stop")


def position_profit(position_id: int) -> float:
    """Realised profit (incl. swap and commission) of a closed position.

    Uses MT5's by-position query (no dates: with dates MT5 ignores `position` and returns every deal,
    including deposits). Also filters by position_id in case the terminal returns extra deals.
    """
    deals = _mt5().history_deals_get(position=position_id) or []
    return round(float(sum(d.profit + d.swap + d.commission for d in deals if d.position_id == position_id)), 2)

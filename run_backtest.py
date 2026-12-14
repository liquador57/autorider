"""Backtest the strategy on HFM XAUUSD history pulled from MT5, or on an offline M1 parquet.

  .venv\Scripts\python.exe run_backtest.py --from 2026-05-01 --to 2026-11-14 --bias both
  .venv\Scripts\python.exe run_backtest.py --strategy snr1.1 --from 2022-01-01 --to 2026-11-19 \n      --history data/history/dukascopy/XAUUSD_M1.parquet          (no MT5 needed; D1 built from M1)
"""
import argparse
from datetime import datetime, timedelta

from config import load
from backtest.engine import run_backtest
from backtest.report import summarize, write_report
from core.risk import SymbolSpec

# HFM XAUUSD contract (mt5 symbol_info 2026-11-20); used when --history runs without MT5
OFFLINE_SPEC = SymbolSpec(contract_size=100.0, tick_size=0.01, tick_value=1.0, volume_min=0.01,
                          volume_step=0.01, volume_max=50.0, digits=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", required=True)
    ap.add_argument("--to", dest="end", required=True)
    ap.add_argument("--bias", choices=["both", "ai"], default="both")
    ap.add_argument("--balance", type=float, default=None, help="start balance (default: account balance)")
    ap.add_argument("--strategy", choices=["liquidity_sweep", "snr1", "tl1", "snr1.1"], default=None,
                    help="default: STRATEGY from config/.env; --bias is ignored for snr1/tl1/snr1.1")
    ap.add_argument("--history", default=None, help="offline M1 parquet (feeds/history.py); skips MT5")
    ap.add_argument("--no-costs", action="store_true", help="switch off spread table, slippage and swap")
    a = ap.parse_args()

    extra = {"STRATEGY": a.strategy} if a.strategy else {}
    if a.no_costs:
        extra.update(COST_SPREAD_BY_HOUR=(), COST_SLIPPAGE=0.0, COST_SWAP_LONG=0.0, COST_SWAP_SHORT=0.0)
    s = load(BIAS_MODE=a.bias, **extra)
    print(f"Strategy: {s.STRATEGY}")
    start, end = datetime.fromisoformat(a.start), datetime.fromisoformat(a.end)
    if a.history:
        from feeds.history import d1_from_m1, load_history_m1
        spec, acc = OFFLINE_SPEC, {"balance": 1000.0}
        full = load_history_m1(a.history, start - timedelta(days=400), end)
        m1, d1 = full.loc[start:end], d1_from_m1(full)       # D1 from M1 incl. 400-day EMA warm-up
        print(f"Offline history {a.history}")
    else:
        from feeds.mt5_data import connect, fetch_d1, load_or_fetch_m1
        spec, acc = connect(s)
        print(f"Account {acc['login']} ({'demo' if acc['is_demo'] else 'REAL'}), {acc['currency']}; "
              f"symbol {s.SYMBOL}; fetching history...")
        m1 = load_or_fetch_m1(s, start, end)
        d1 = fetch_d1(s.SYMBOL, start - timedelta(days=400), end)   # long history: D1 EMA warm-up
    if m1.empty:
        raise SystemExit("No 1-minute history returned for that range.")
    print(f"M1 bars: {len(m1)} from {m1.index[0]} to {m1.index[-1]}")

    if a.bias == "ai":
        from bias.gemini_bias import cached_bias
        lookup = lambda d: cached_bias(d, s)  # noqa: E731
    else:
        lookup = lambda d: "both"  # noqa: E731
    balance = a.balance if a.balance is not None else acc["balance"]
    res = run_backtest(m1, d1, spec, s, lookup, start_balance=balance)
    out = write_report(res, s.REPORTS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S"))
    print(summarize(res))
    print(f"Report: {out.resolve()}")


if __name__ == "__main__":
    main()

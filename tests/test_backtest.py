from datetime import date

import pandas as pd

from config import load
from core.risk import SymbolSpec
from backtest.engine import run_backtest
from backtest.report import write_report
from tests.helpers import NO_COSTS, bars

S = load(BIAS_MODE="ai", **NO_COSTS)
SPEC = SymbolSpec(100, 0.01, 1.0, 0.01, 0.01, 50, 2)
D1 = bars([(2410, 2420, 2400, 2410)], "2026-07-16", "D")


def m1_from_5m(rows, start):
    """Expand 5M candles into 1M candles that resample back to the same OHLC."""
    out = []
    for o, h, l, c in rows:
        if c >= o:   # o -> l -> h -> c
            out += [(o, o, o, o), (o, o, l, l), (l, h, l, h), (h, h, c, c), (c, c, c, c)]
        else:        # o -> h -> l -> c
            out += [(o, o, o, o), (o, h, o, h), (h, h, l, l), (l, c, l, c), (c, c, c, c)]
    return bars(out, start, "1min")


PRE = [(2410, 2410.2, 2409.8, 2410)] * 18                       # 10:00 .. 11:25
DAY = PRE + [
    (2403, 2404, 2402, 2403), (2403, 2404, 2402, 2403), (2403, 2406, 2402, 2404),   # 11:30-11:40
    (2404, 2405, 2401, 2402), (2402, 2403, 2400, 2401), (2401, 2402, 2398, 2400.5),  # 11:45-11:55 sweep
    (2400, 2402, 2399, 2401), (2401, 2402, 2399.5, 2400), (2400, 2405, 2400, 2404.5),  # 12:00-12:10 OB 12:05
    (2404.5, 2408, 2404, 2407),                                                     # 12:15 BOS
    (2407, 2407.5, 2401.5, 2402.5),                                                 # 12:20 fill at 2402
    (2402.5, 2421, 2402, 2420.5),                                                   # 12:25 TP1 2420 (=PDH)
] + [(2415, 2415.2, 2414.8, 2415)] * 12
M1 = m1_from_5m(DAY, "2026-07-17 10:00")


def test_backtest_on_scripted_day_makes_one_trade():
    res = run_backtest(M1, D1, SPEC, S, bias_lookup=lambda d: "Bullish")
    assert len(res.trades) == 1
    tr = res.trades[0]
    assert tr.direction == "long" and tr.entry == 2402.0 and tr.stop == 2399.0
    assert abs(tr.r - 6.0) < 1e-9
    assert abs(tr.pnl - 108.0) < 1e-6          # 0.06 lots x $300 risk/lot x 6R
    assert abs(res.equity.iloc[-1] - 1108.0) < 1e-6


def test_bearish_bias_takes_no_long():
    res = run_backtest(M1, D1, SPEC, S, bias_lookup=lambda d: "Bearish")
    assert res.trades == []


def test_day_without_previous_d1_is_skipped():
    res = run_backtest(M1, D1.iloc[0:0], SPEC, S, bias_lookup=lambda d: "Bullish")
    assert res.trades == [] and [k.reason for k in res.skips] == ["no_previous_day"]


def test_no_lookahead_bias_lookup_called_with_trading_date_only():
    seen = []
    run_backtest(M1, D1, SPEC, S, bias_lookup=lambda d: seen.append(d) or "Bullish")
    assert seen == [date(2026, 7, 17)]


def test_write_report(tmp_path):
    res = run_backtest(M1, D1, SPEC, S, bias_lookup=lambda d: "Bullish")
    out = write_report(res, tmp_path)
    text = (out / "summary.txt").read_text()
    assert "Trades: 1" in text and "Win rate: 100.0%" in text
    assert (out / "trades.csv").exists() and (out / "equity.png").exists()


# ---------------------------------------------------------------- SNR1
from dataclasses import replace  # noqa: E402

from tests.test_snr1 import BREAK, ENGULF, PULLBACK, frame  # noqa: E402

SNR = replace(load(STRATEGY="snr1", **NO_COSTS), SNR1_MIN_TOUCHES=1, SNR1_STOP_BUFFER_ATR=0.0, SNR1_MIN_RR=0.5,
              SNR1_STOP_BUFFER=1.0)   # zones 3851.8 (TP1) and 3841.8 (TP2)
AFTER = [(3856, 3856.5, 3851.0, 3852.0), (3852, 3852.5, 3841.0, 3842.0)] + [(3845, 3845.2, 3844.8, 3845)] * 3


def snr_m1(start):
    df = frame(BREAK, PULLBACK, ENGULF)
    rows = [tuple(r) for r in df[["open", "high", "low", "close"]].itertuples(index=False)] + AFTER
    return m1_from_5m(rows, start)


def test_snr1_backtest_takes_trade_and_partials_one_third():
    res = run_backtest(snr_m1("2026-07-17 00:00"), D1, SPEC, SNR, bias_lookup=lambda d: "Bearish")
    assert len(res.trades) == 1
    tr = res.trades[0]
    assert tr.direction == "short" and tr.entry == 3856.0 and tr.stop == 3862.5
    assert tr.tp1 == 3851.8 and tr.tp2 == 3841.8
    expected_r = ((1 / 3) * (3856.0 - 3851.8) + (2 / 3) * (3856.0 - 3841.8)) / 6.5
    assert abs(tr.r - expected_r) < 1e-9
    assert tr.bias == "n/a"


def test_snr1_small_lot_no_split():
    res = run_backtest(snr_m1("2026-07-17 00:00"), D1, SPEC, SNR, bias_lookup=lambda d: "Bearish",
                       start_balance=300.0)                 # 3% of $300 = 0.01 lot: can't close a third
    (tr,) = res.trades
    assert tr.lots == 0.01
    assert abs(tr.r - (3856.0 - 3851.8) / 6.5) < 1e-9     # all out at TP1


def test_snr1_state_survives_day_change():
    # engulfing bar is 23:55; the break and pullback happen the day before the fill
    res = run_backtest(snr_m1("2026-07-16 21:15"), D1, SPEC, SNR, bias_lookup=lambda d: "Bearish")
    (tr,) = res.trades
    assert tr.opened == pd.Timestamp("2026-07-17 00:01")


def test_m5_window_reaches_back_over_the_weekend():
    from backtest.engine import _m5_window
    fri = pd.date_range("2026-07-17 12:00", "2026-07-17 23:55", freq="5min")
    mon = pd.date_range("2026-07-20 01:00", "2026-07-20 03:00", freq="5min")
    m5 = pd.DataFrame({"close": 1.0}, index=fri.append(mon))
    day = pd.Timestamp("2026-07-20")
    win = _m5_window(m5, day, day + pd.Timedelta(days=1), history_bars=100)
    assert (win.index < day).sum() == 100                          # Friday bars included
    assert win.index[-1] == mon[-1]

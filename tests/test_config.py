from config import load


def test_defaults():
    s = load()
    assert s.RISK_PCT == 0.02
    assert s.ALLOW_LIVE is False
    assert s.FAST_MULT == 1.5
    assert s.MIN_RR == 2.0
    assert s.SYMBOL == "XAUUSD"


def test_default_strategy_unchanged():
    s = load()
    assert s.STRATEGY == "liquidity_sweep"
    assert s.RISK_PCT == 0.02 and s.TP1_CLOSE_FRACTION == 0.5 and s.MAX_LOSSES_PER_DAY == 2


def test_snr1_overrides():
    s = load(STRATEGY="snr1")
    assert s.RISK_PCT == 0.03
    assert abs(s.TP1_CLOSE_FRACTION - 1 / 3) < 1e-12
    assert s.MAX_LOSSES_PER_DAY >= 10_000 and s.MAX_TRADES_PER_DAY >= 10_000
    assert s.MAX_OPEN_TRADES == 1
    assert (s.SNR1_LOOKBACK, s.SNR1_SWING_N, s.SNR1_PULLBACK_BARS) == (85, 3, 20)
    assert (s.SNR1_PULLBACK_TOL, s.SNR1_STOP_BUFFER, s.SNR1_ZONE_WIDTH) == (1.50, 1.50, 8.0)
    assert (s.SNR1_MIN_TOUCHES, s.SNR1_MIN_RR) == (2, 1.5)


def test_orderplan_market_default_false():
    from core.risk import OrderPlan
    assert OrderPlan("long", 1.0, 0.5, 2.0, None, 0.01, 2.0).market is False

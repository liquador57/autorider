"""All settings in one place. Secrets come from .env (never committed)."""
import os
from dataclasses import dataclass, replace
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


@dataclass(frozen=True)
class Settings:
    # instrument / account
    SYMBOL: str = "XAUUSD"
    ALLOW_LIVE: bool = False          # only the trader flips this
    MAGIC: int = 171117

    # risk
    RISK_PCT: float = 0.02
    MIN_RR: float = 2.0
    TP1_CLOSE_FRACTION: float = 0.5
    MAX_TRADES_PER_DAY: int = 2
    MAX_OPEN_TRADES: int = 1
    MAX_LOSSES_PER_DAY: int = 2

    # session (Kuala Lumpur time)
    WINDOW_START_HOUR_KL: int = 17
    WINDOW_END_HOUR_KL: int = 24      # midnight
    FRIDAY_CUTOFF_HOUR_KL: int = 22

    # structure
    SWING_N: int = 2
    BOS_MAX_BARS: int = 20
    ORDER_EXPIRY_BARS: int = 12
    STOP_BUFFER: float = 0.50          # fixed-dollar fallback (no range history)
    MIN_STOP_DISTANCE: float = 1.50
    STOP_BUFFER_RANGE: float = 0.15    # x average 15M candle range (previous 96 candles)
    MIN_STOP_RANGE: float = 0.5
    EQUAL_TOL: float = 0.30
    IFVG_LOOKBACK: int = 30

    # regime
    FAST_MULT: float = 1.5
    FAST_LOOKBACK: int = 96

    # spread guard
    SPREAD_MULT: float = 3.0
    SPREAD_LOOKBACK: int = 60

    # bias
    BIAS_MODE: str = "ai"             # "ai" | "both"
    BIAS_MIN_CONFIDENCE: int = 6
    GEMINI_API_KEY: str = ""

    # phone alerts (Telegram, send-only); both empty = off
    TELEGRAM_BOT_TOKEN: str = ""
    TELEGRAM_CHAT_ID: str = ""

    # paths
    DATA_DIR: Path = Path("data")
    REPORTS_DIR: Path = Path("reports")

    # strategy switch: "liquidity_sweep" (notes/Strategies/Liquidity Sweep.md) | "snr1" (SNR1.md) | "tl1" (TL1.md) | "snr1.1"
    STRATEGY: str = "liquidity_sweep"

    # SNR1 (5M trendline break -> pullback -> engulfing)
    SNR1_LOOKBACK: int = 85            # bars for trend + S/R; 85 set 2026-11-23 (81-88 only range positive Aug-Nov and Jan-Aug; was 100)
    SNR1_SWING_N: int = 3              # candles each side of a swing
    SNR1_PULLBACK_BARS: int = 20       # bars after the break to get the pullback + engulfing
    SNR1_PULLBACK_TOL: float = 1.50    # $ from the trendline that counts as a pullback
    SNR1_STOP_BUFFER: float = 1.50     # $ beyond the pullback high/low; used only when SNR1_STOP_BUFFER_ATR = 0
    SNR1_STOP_BUFFER_ATR: float = 0.25 # buffer = k x 5M ATR(14); 0 = fixed $ above. 0.25 set 2026-11-20 (OOS +15.6R vs 0.3 +14.4R)
    SNR1_ZONE_WIDTH: float = 8.0       # $ max height of an S/R zone (60-80 pips)
    SNR1_MIN_TOUCHES: int = 2
    SNR1_MIN_RR: float = 1.5
    SNR1_RISK_PCT: float = 0.03        # demo default since 2026-11-20 (was 0.09 = 3 x 3%)
    SNR1_CONFIRM: bool = True          # False = enter on the pullback touch, no engulfing candle (test switch)
    SNR1_CANCEL_ON_RECLAIM: bool = False   # True = a close back across the line cancels the setup
    SNR1_PARTIAL: bool = True          # False = no 1/3 close at TP1 (stop to entry at TP1, all runs to TP2) - test switch
    # SNR1.1 = SNR1 + zone bounce (core/zonebounce.py), one trade slot each
    ZB_MIN_TOUCHES: int = 3            # zones to bounce from and to target
    ZB_STOP_BUFFER: float = 1.50       # $ beyond the engulfing pair's low/high
    ZB_RISK_PCT: float = 0.01
    ZB_MAX_LOSSES_PER_DAY: int = 1     # zone bounce stops for the day after any loss (SNR1 or ZB)
    ZB_TREND_EMA: int = 50             # long only if last closed D1 close > EMA(n), short only if below; 0 = off.
                                       # Added 2026-11-20: OOS +36.8R / DD 25.6% vs +30.9R / 31.6% without

    # Backtest trading costs (backtest/engine.py only; live trading ignores these). Added 2026-11-20.
    COST_SPREAD_BY_HOUR: tuple = (     # $ spread per broker-server hour 0..23; bar spread = max(bar, table). () = off.
        # Dukascopy ASK-BID hourly median shape (scripts/spread_profile.py), scaled so server hours 9-18 = HFM's
        # live 0.36, floored at HFM's 0.34. MT5 bars only report the bar minimum (0.34-0.36): no hourly profile.
        0.44, 0.44, 0.41, 0.41, 0.40, 0.40, 0.41, 0.41, 0.39, 0.39, 0.37, 0.36,
        0.36, 0.36, 0.36, 0.35, 0.36, 0.35, 0.35, 0.34, 0.36, 0.35, 0.35, 0.38,
    )
    COST_SLIPPAGE: float = 0.10        # $ worse fill on market entries and on stop / breakeven / forced exits
    COST_SWAP_LONG: float = -60.0      # $ per 1.00 lot per server-midnight rollover (ASSUMED: MT5 MCP has no swap field)
    COST_SWAP_SHORT: float = 0.0       # credit not counted (conservative)
    COST_SWAP_TRIPLE_WEEKDAY: int = 2  # Wednesday rollover charges 3 nights
    # Early breakeven (backtest only, 2026-11-23 test): before TP1, once price reaches the trigger, stop moves to
    # entry + BE_LOCK_R x risk + BE_LOCK_USD (negative = deeper, still on the loss side). Trigger 0 = off.
    BE_TRIGGER_R: float = 0.0          # trigger at this many R in profit
    BE_TRIGGER_TP1: float = 0.0        # or at this fraction of the way to TP1 (used when BE_TRIGGER_R = 0)
    BE_LOCK_R: float = 0.0
    BE_LOCK_USD: float = 0.0
    BT_TICK_RESOLVE: bool = True       # backtest: unclear M1 bars (stop+target, or fill+target) replayed in tick order
    BT_TICK_FETCH: bool = True         # download missing Dukascopy tick hours (cached in data/cache/ticks); False = cache only
    BT_TICK_FULL: bool = False         # SLOW mode: replay every tick leg of every M1 bar with an order/trade open

    # TL1 (5M trendline bounce, with the trend; fork of SNR1)
    TL1_LOOKBACK: int = 100            # bars for trend + S/R
    TL1_SWING_N: int = 3
    TL1_TOUCH_TOL: float = 1.50        # $ from the trendline that counts as a touch
    TL1_SIGNAL_BARS: int = 6           # bars (touch bar included) to get the engulfing
    TL1_STOP_BUFFER: float = 1.00      # $ beyond the pullback low/high
    TL1_ZONE_WIDTH: float = 8.0
    TL1_MIN_TOUCHES: int = 2
    TL1_MIN_RR: float = 1.5
    TL1_NO_ZONE_RR: float = 0.0        # target in R when no zone ahead (0 = skip). 2R tested 2026-11-20: worse
    TL1_RISK_PCT: float = 0.03
    TL1_ENTRY: str = "engulf"         # "engulf" (old) | "limit" = limit order on the line (2026-11-23 fix)
    TL1_STOP_ATR: float = 0.25        # limit mode: stop = max(k x 5M ATR14, TL1_MIN_STOP)
    TL1_MIN_STOP: float = 3.0         # $ minimum stop (trader rule)
    TL1_TP_RR: float = 2.0            # limit mode: target in R
    TL1_BE_AT_R: float = 0.0          # limit mode: stop to entry at this R (0 = off)
    TL1_HOURS: tuple = ()             # limit mode: ((start, end), ...) server hours for new orders; () = 24/5
    TL1_LIMIT_OFFSET: float = 0.0     # limit mode: $ the limit sits on the trend side of the line (above a rising line)
    TL1_LIMIT_OFFSET_ATR: float = 0.0 # limit mode: extra offset in 5M ATR14 units


def for_strategy(s: Settings) -> Settings:
    """Apply the strategy's own risk/management rules on top of the shared settings."""
    if s.STRATEGY == "snr1.1":     # SNR1 at SNR1_RISK_PCT + zone bounce at ZB_RISK_PCT, max 1 open each
        return replace(s, RISK_PCT=s.SNR1_RISK_PCT, TP1_CLOSE_FRACTION=1 / 3, MAX_TRADES_PER_DAY=10_000,
                       MAX_LOSSES_PER_DAY=10_000, MAX_OPEN_TRADES=2)
    if s.STRATEGY == "snr1":
        return replace(s, RISK_PCT=s.SNR1_RISK_PCT, TP1_CLOSE_FRACTION=1 / 3 if s.SNR1_PARTIAL else 0.0, MAX_TRADES_PER_DAY=10_000,
                       MAX_LOSSES_PER_DAY=10_000, MAX_OPEN_TRADES=1)
    if s.STRATEGY == "tl1":
        frac = 0.0 if s.TL1_ENTRY == "limit" else 1 / 3     # limit mode: whole position, optional breakeven
        return replace(s, RISK_PCT=s.TL1_RISK_PCT, TP1_CLOSE_FRACTION=frac, MAX_TRADES_PER_DAY=10_000,
                       MAX_LOSSES_PER_DAY=10_000, MAX_OPEN_TRADES=1)
    return s


def load(**overrides) -> Settings:
    if load_dotenv:
        load_dotenv(Path(__file__).with_name(".env"), override=True)   # pick up edits to .env
    s = Settings(
        SYMBOL=os.getenv("MT5_SYMBOL") or "XAUUSD",
        GEMINI_API_KEY=os.getenv("GEMINI_API_KEY", ""),
        TELEGRAM_BOT_TOKEN=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        TELEGRAM_CHAT_ID=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
        STRATEGY=os.getenv("STRATEGY") or "liquidity_sweep",
    )
    return for_strategy(replace(s, **overrides) if overrides else s)

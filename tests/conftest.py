"""Tests use code defaults, never the trader's .env (e.g. STRATEGY=snr1).
Patched at import time because some test modules call load() at module level."""
import os

import config

config.load_dotenv = None
os.environ.pop("STRATEGY", None)
for _k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):   # tests never message the trader's phone
    os.environ.pop(_k, None)

# tests never download tick data or read the real tick cache (backtest/ticks.py)
from pathlib import Path as _Path  # noqa: E402

import backtest.ticks as _ticks  # noqa: E402

_ticks.CACHE = _Path(__file__).parent / "_no_tick_cache"
_ticks.fetch_hour = lambda *a, **k: None
_ticks.RAW = _Path(__file__).parent / "_no_tick_cache_raw"
_ticks._download = lambda *a, **k: None

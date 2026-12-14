from types import SimpleNamespace
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import feeds.mt5_data as md


def test_offset_falls_back_to_last_bar_when_tick_empty(monkeypatch):
    srv = int((pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None) + pd.Timedelta(hours=2)).timestamp())
    fake = SimpleNamespace(
        symbol_info_tick=lambda s: SimpleNamespace(time=0),
        copy_rates_from_pos=lambda s, tf, a, n: np.array([(srv,)], dtype=[("time", "i8")]),
        TIMEFRAME_M1=1,
    )
    monkeypatch.setattr(md, "_mt5", lambda: fake)
    observed, _ = md.verify_server_offset("XAUUSD")
    assert observed == 2.0

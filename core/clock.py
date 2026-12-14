"""Broker server time <-> Kuala Lumpur time.

HFM-style servers run on New York time + 7h, so their day rolls over at the
NY 17:00 close. All price frames are indexed in (naive) server time.
"""
from zoneinfo import ZoneInfo

import pandas as pd

NY = ZoneInfo("America/New_York")
KL = ZoneInfo("Asia/Kuala_Lumpur")
SERVER_MINUS_NY = pd.Timedelta(hours=7)


def server_to_kl(t: pd.Timestamp) -> pd.Timestamp:
    ny_wall = pd.Timestamp(t) - SERVER_MINUS_NY
    return ny_wall.tz_localize(NY, ambiguous=False, nonexistent="shift_forward").tz_convert(KL)


def in_entry_window(t_server, s) -> bool:
    kl = server_to_kl(t_server)
    return bool(s.WINDOW_START_HOUR_KL <= kl.hour < s.WINDOW_END_HOUR_KL)


def friday_cutoff(t_server, s) -> bool:
    kl = server_to_kl(t_server)
    return bool(kl.weekday() == 4 and kl.hour >= s.FRIDAY_CUTOFF_HOUR_KL)

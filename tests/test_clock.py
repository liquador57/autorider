import pandas as pd
from config import load
from core.clock import server_to_kl, in_entry_window, friday_cutoff

S = load()
T = pd.Timestamp


def test_server_to_kl_summer():
    # NY+7 rule: 12:30 server = 05:30 EDT = 09:30 UTC = 17:30 KL
    kl = server_to_kl(T("2026-07-15 12:30"))
    assert (kl.hour, kl.minute) == (17, 30)


def test_window_summer():
    assert in_entry_window(T("2026-07-15 12:30"), S) is True
    assert in_entry_window(T("2026-07-15 10:30"), S) is False  # 15:30 KL


def test_window_winter_dst():
    # 12:30 server = 05:30 EST = 10:30 UTC = 18:30 KL
    assert in_entry_window(T("2026-01-15 12:30"), S) is True
    # 18:30 server = 11:30 EST = 16:30 UTC = 00:30 KL next day
    assert in_entry_window(T("2026-01-15 18:30"), S) is False


def test_friday_cutoff():
    # 2026-07-17 is a Friday. 22:15 KL = 14:15 UTC = 10:15 EDT = 17:15 server
    assert friday_cutoff(T("2026-07-17 17:15"), S) is True
    # 21:45 KL = 16:45 server
    assert friday_cutoff(T("2026-07-17 16:45"), S) is False
    # Thursday same time is not cut off
    assert friday_cutoff(T("2026-07-16 17:15"), S) is False

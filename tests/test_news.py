import pandas as pd
from feeds.news import parse_events, tag_for, NewsEvent

RAW = [
    {"title": "CPI m/m", "country": "USD", "date": "2026-11-12T08:30:00-05:00", "impact": "High"},
    {"title": "Retail Sales", "country": "USD", "date": "2026-11-12T10:00:00-05:00", "impact": "Medium"},
    {"title": "Bad", "country": "EUR", "date": "not-a-date", "impact": "High"},
]


def test_filters_high_only():
    ev = parse_events(RAW)
    assert ev == [NewsEvent(pd.Timestamp("2026-11-12 13:30"), "USD", "CPI m/m")]


def test_tag_within_30_min():
    ev = parse_events(RAW)
    assert tag_for(pd.Timestamp("2026-11-12 13:55"), ev) == "USD CPI m/m"
    assert tag_for(pd.Timestamp("2026-11-12 13:05"), ev) == "USD CPI m/m"


def test_tag_none_outside():
    assert tag_for(pd.Timestamp("2026-11-12 14:01"), parse_events(RAW)) is None

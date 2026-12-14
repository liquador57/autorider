"""Previous broker-day high/low."""
from dataclasses import dataclass
from datetime import date

import pandas as pd


@dataclass(frozen=True)
class Levels:
    pdh: float
    pdl: float
    day: date


def previous_day_levels(d1: pd.DataFrame, t) -> Levels | None:
    """Last completed D1 bar before t's broker day (Monday -> Friday)."""
    today = pd.Timestamp(t).normalize()
    prev = d1[d1.index.normalize() < today]
    if prev.empty:
        return None
    row = prev.iloc[-1]
    return Levels(pdh=float(row["high"]), pdl=float(row["low"]), day=prev.index[-1].date())

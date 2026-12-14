"""Chart overlay for the trendline strategies (SNR1/TL1): trendline + S/R zones on 5M bars.

Uses the same detectors as the bot, so the dashboard draws what the bot sees.
"""
import pandas as pd

from core.snr1_structure import Trendline, line_value, sr_zones, trend_and_line


def _ts(t) -> int:
    return int(pd.Timestamp(t).timestamp())


def line_points(line: Trendline, m5: pd.DataFrame) -> list[dict]:
    """Line value on every bar from the first anchor to the last bar (extended like a chart ray)."""
    out = []
    for t in m5.index[m5.index >= line.t0]:
        v = line_value(line, m5, t)
        if v is not None:
            out.append({"time": _ts(t), "value": round(v, 2)})
    return out


def snr1_overlay(m5: pd.DataFrame, s, locked: dict | None = None) -> dict:
    """m5 = 5M bars, last row may still be forming. `locked` = the line the bot is watching
    after a break ({"side", "t0", "p0", "t1", "p1"}), drawn instead of the live one."""
    closed = m5.iloc[:-1]
    if len(closed) < 2:
        return {"trend": "none", "line": [], "zones": [], "locked": False, "side": None}
    now = closed.index[-1]
    trend, line = trend_and_line(closed, now, s.SNR1_LOOKBACK, s.SNR1_SWING_N)
    side = None
    if locked:
        line = Trendline(pd.Timestamp(locked["t0"]), float(locked["p0"]),
                         pd.Timestamp(locked["t1"]), float(locked["p1"]))
        side = locked.get("side")
    zones = sr_zones(closed, now, s.SNR1_LOOKBACK, s.SNR1_SWING_N, s.SNR1_ZONE_WIDTH, s.SNR1_MIN_TOUCHES)
    pts = line_points(line, m5) if line is not None else []
    anchors = [{"time": _ts(line.t0), "value": line.p0}, {"time": _ts(line.t1), "value": line.p1}] if line else []
    return {"trend": trend, "line": pts, "anchors": anchors, "locked": bool(locked), "side": side,
            "zones": [{"top": z.top, "bottom": z.bottom, "touches": z.touches} for z in zones]}

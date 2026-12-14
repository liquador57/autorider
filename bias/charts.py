"""Daily + 4H candle charts for the AI bias read. Only bars closed before the day."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import mplfinance as mpf  # noqa: E402
import pandas as pd  # noqa: E402

STYLE = mpf.make_mpf_style(base_mpf_style="nightclouds", gridstyle=":")


def bias_chart_frames(d1: pd.DataFrame, h4: pd.DataFrame, day, d1_bars=60, h4_bars=90):
    day = pd.Timestamp(day).normalize()
    d = d1[d1.index < day].iloc[-d1_bars:]
    h = h4[h4.index + pd.Timedelta("4h") <= day].iloc[-h4_bars:]
    return d, h


def render_bias_charts(d1, h4, day, levels, out_dir) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d, h = bias_chart_frames(d1, h4, day)
    tag = pd.Timestamp(day).strftime("%Y-%m-%d")
    paths = []
    for name, frame in (("D1", d), ("H4", h)):
        p = out / f"{tag}_{name}.png"
        mpf.plot(frame.rename(columns=str.capitalize)[["Open", "High", "Low", "Close"]], type="candle",
                 style=STYLE, title=f"XAUUSD {name} up to {tag}",
                 hlines=dict(hlines=[levels.pdh, levels.pdl], colors=["#e74c3c", "#2ecc71"], linestyle="--"),
                 savefig=dict(fname=str(p), dpi=100), figsize=(10, 6))
        paths.append(p)
    return paths[0], paths[1]

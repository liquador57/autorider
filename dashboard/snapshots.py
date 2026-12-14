"""Trade snapshots for the dashboard: a chart at entry and a chart at exit, as PNG files.

Built after the fact from MT5 history (deals of the position + 5M bars), so the live bot is untouched.
Both charts draw the lines the bot traded: the locked trendline and the S/R zones as they stood at entry,
plus entry / stop / TP1 / TP2. The entry chart only uses bars up to the entry bar (what the bot saw); the
exit chart runs from before the entry to after the exit, with the trendline extended and every fill marked.
Files: data/shots/<ticket>_entry.png and _exit.png.
"""
import threading
from pathlib import Path

import pandas as pd

KINDS = ("entry", "exit")
_lock = threading.Lock()          # matplotlib is not thread-safe; Flask serves in threads

C = {"bg": "#0f141b", "grid": "#1e2733", "text": "#c9d4e0", "up": "#26a69a", "down": "#ef5350",
     "entry": "#4fa3ff", "stop": "#ef5350", "tp": "#26a69a", "line": "#f5c542", "exit": "#f5f5f5",
     "zr": "#ef5350", "zs": "#26a69a"}


def shot_dir(s) -> Path:
    return Path(s.DATA_DIR) / "shots"


def shot_path(s, ticket: int, kind: str) -> Path:
    return shot_dir(s) / f"{int(ticket)}_{kind}.png"


def pair_trades(events: list[dict]) -> list[dict]:
    """Each `filled` event joined with the next `closed` event of the same slot (None while open), plus the
    trendline the bot had locked (last status `line` before the fill; zone bounce trades have none)."""
    out, open_by_slot, line = [], {}, None
    for e in events:
        kind = e.get("type")
        if kind == "status":
            if "line" in e:          # line: None = unlocked, so forget the old one
                line = e["line"]
        elif kind in ("start", "stop"):
            line = None
        elif kind == "filled" and e.get("ticket"):
            slot = e.get("slot", "main")
            t = {"ticket": int(e["ticket"]), "slot": slot, "filled": e, "closed": None,
                 "line": line if slot != "zb" else None}
            open_by_slot[slot] = t
            out.append(t)
        elif kind == "closed":
            t = open_by_slot.pop(e.get("slot", "main"), None)
            if t is not None:
                t["closed"] = e
    return out


# ------------------------------------------------------------------ drawing (no MT5 here)
def _candles(ax, df: pd.DataFrame):
    import numpy as np
    x = np.arange(len(df))
    up = df["close"].to_numpy() >= df["open"].to_numpy()
    for mask, col in ((up, C["up"]), (~up, C["down"])):
        ax.vlines(x[mask], df["low"].to_numpy()[mask], df["high"].to_numpy()[mask], color=col, linewidth=0.8)
        lo = np.minimum(df["open"], df["close"]).to_numpy()[mask]
        hi = np.maximum(df["open"], df["close"]).to_numpy()[mask]
        ax.bar(x[mask], np.maximum(hi - lo, 0.01), bottom=lo, width=0.65, color=col, linewidth=0)
    return x


def _xpos(df: pd.DataFrame, t) -> float:
    """Bar position of a time (the bar that contains it)."""
    return float(max(0, df.index.searchsorted(pd.Timestamp(t), side="right") - 1))


def _level(ax, y, col, label, style="--"):
    if y is None or pd.isna(y):
        return
    ax.axhline(y, color=col, linestyle=style, linewidth=1, alpha=0.9)
    ax.annotate(f"{label} {y:.2f}", xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(4, 0),
                textcoords="offset points", va="center", fontsize=8, color=col)


def render(df: pd.DataFrame, trade: dict, kind: str, path: Path, overlay: dict | None = None) -> Path:
    """trade: direction, entry_time, entry, stop, tp1, tp2, exits [(time, price, volume)], r, profit, ticket."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with _lock:
        fig, ax = plt.subplots(figsize=(11, 5.2), dpi=110)
        try:
            fig.patch.set_facecolor(C["bg"])
            ax.set_facecolor(C["bg"])
            for sp in ax.spines.values():
                sp.set_color(C["grid"])
            ax.tick_params(colors=C["text"], labelsize=8)
            ax.grid(color=C["grid"], linewidth=0.5)
            x = _candles(ax, df)
            if overlay:
                for z in overlay.get("zones", []):
                    col = C["zr"] if z["bottom"] > trade["entry"] else C["zs"]
                    ax.axhspan(z["bottom"], z["top"], color=col, alpha=0.08)
                    ax.annotate(f"{z['touches']}x", xy=(0.005, z["top"]), xycoords=("axes fraction", "data"),
                                fontsize=7, color=col, va="bottom")
                pts = [(_xpos(df, pd.Timestamp(p["time"], unit="s")), p["value"]) for p in overlay.get("line", [])
                       if df.index[0] <= pd.Timestamp(p["time"], unit="s") <= df.index[-1]]
                if pts:
                    ax.plot(*zip(*pts), color=C["line"], linewidth=1.4)
                for a in overlay.get("anchors", []):
                    t = pd.Timestamp(a["time"], unit="s")
                    if df.index[0] <= t <= df.index[-1]:
                        ax.scatter([_xpos(df, t)], [a["value"]], s=22, color=C["line"], zorder=4)
            ex = _xpos(df, trade["entry_time"])
            _level(ax, trade["entry"], C["entry"], "entry")
            _level(ax, trade["stop"], C["stop"], "SL")
            _level(ax, trade.get("tp1"), C["tp"], "TP1")
            _level(ax, trade.get("tp2"), C["tp"], "TP2", style=":")
            long = trade["direction"] == "long"
            ax.scatter([ex], [trade["entry"]], marker="^" if long else "v", s=90, color=C["entry"], zorder=5,
                       edgecolors="white", linewidths=0.6)
            title = f"#{trade['ticket']}  {trade['direction'].upper()}  entry {pd.Timestamp(trade['entry_time']):%Y-%m-%d %H:%M}"
            if kind == "exit":
                for t, px, _vol in trade.get("exits", []):
                    ax.scatter([_xpos(df, t)], [px], marker="X", s=80, color=C["exit"], zorder=6,
                               edgecolors="black", linewidths=0.5)
                    ax.annotate(f"exit {px:.2f}", xy=(_xpos(df, t), px), xytext=(6, -12 if long else 8),
                                textcoords="offset points", fontsize=8, color=C["exit"])
                if trade.get("exits"):
                    title += f"  →  exit {pd.Timestamp(trade['exits'][-1][0]):%H:%M}"
                if trade.get("r") is not None:
                    title += f"   {float(trade['r']):+.2f}R"
                if trade.get("profit") is not None:
                    title += f"  ({float(trade['profit']):+.2f})"
            else:
                title += "   (what the bot saw at entry)"
            ax.set_title(title + "   [server time]", color=C["text"], fontsize=10, loc="left")
            step = max(1, len(df) // 10)
            ax.set_xticks(x[::step])
            ax.set_xticklabels([f"{t:%m-%d %H:%M}" for t in df.index[::step]], rotation=0)
            ax.set_xlim(-1, len(df) + 1)
            lo = min(df["low"].min(), trade["stop"], trade["entry"])
            hi = max(df["high"].max(), trade["stop"], trade["entry"])
            for tp in (trade.get("tp1"), trade.get("tp2")):
                if tp is not None and not pd.isna(tp) and abs(tp - trade["entry"]) < 6 * (hi - lo):
                    lo, hi = min(lo, tp), max(hi, tp)
            pad = (hi - lo) * 0.06
            ax.set_ylim(lo - pad, hi + pad)
            ax.yaxis.tick_right()
            fig.tight_layout()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.png")
            fig.savefig(tmp, facecolor=fig.get_facecolor())
            tmp.replace(path)
        finally:
            plt.close(fig)
    return path


def exit_overlay(ov: dict | None, m5: pd.DataFrame) -> dict | None:
    """The entry-time lines for the exit chart: same zones, trendline extended to the end of `m5`
    (m5 must contain both anchors; the line is measured in bars). render() clips it to its window."""
    if not ov:
        return None
    from core.snr1_structure import Trendline
    from dashboard.overlay import line_points
    a = ov.get("anchors") or []
    line = []
    if len(a) == 2:
        tl = Trendline(pd.Timestamp(a[0]["time"], unit="s"), a[0]["value"],
                       pd.Timestamp(a[1]["time"], unit="s"), a[1]["value"])
        line = line_points(tl, m5)
    return {**ov, "line": line}


# ------------------------------------------------------------------ MT5 side
def trade_from_mt5(mt5, ticket: int, pair: dict | None = None) -> dict | None:
    """Entry/exit fills of a position from MT5 deal history (server time)."""
    deals = mt5.history_deals_get(position=int(ticket))
    if not deals:
        return None
    ins = [d for d in deals if d.entry == mt5.DEAL_ENTRY_IN]
    outs = [d for d in deals if d.entry in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY)]
    if not ins:
        return None
    d0 = ins[0]
    f = (pair or {}).get("filled") or {}
    c = (pair or {}).get("closed") or {}
    return {"ticket": int(ticket), "direction": "long" if d0.type == mt5.DEAL_TYPE_BUY else "short",
            "entry_time": pd.Timestamp(d0.time, unit="s"), "entry": float(d0.price),
            "closed": sum(d.volume for d in outs) >= sum(d.volume for d in ins) - 1e-9,   # fully closed in MT5
            "stop": float(f.get("stop") or 0) or None, "tp1": f.get("tp1"), "tp2": f.get("tp2"),
            "exits": [(pd.Timestamp(d.time, unit="s"), float(d.price), float(d.volume)) for d in outs],
            "profit": round(sum(d.profit + d.swap for d in outs) + sum(d.commission for d in ins + outs), 2)
                      if outs else c.get("profit"),   # entry commission counts too (matches MT5 net)
            "r": c.get("r")}


def save_finished(s, events: list[dict], mt5=None, tries: dict | None = None, max_tries: int = 5) -> list[int]:
    """Save entry + exit charts for every finished trade (win or loss) that has no exit chart yet.
    Finished = a journal `closed` event, or MT5 deal history says so (it closed while the bot was down).
    `tries` counts failed attempts per ticket so a trade MT5 can't find is not retried forever;
    a trade that is simply still open does not count as a failure."""
    tries = {} if tries is None else tries
    done = []
    for p in pair_trades(events):
        t = p["ticket"]
        if shot_path(s, t, "exit").exists() or tries.get(t, 0) >= max_tries:
            continue
        try:
            res = make_shots(s, t, p, mt5=mt5)
            if res.get("closed") is False:             # still open: try again next round, no penalty
                continue
            ok = res.get("exit") is not None
        except Exception as exc:                       # noqa: BLE001 - keep the loop alive
            print(f"[shots] #{t}: {exc}")
            ok = False
        if ok:
            done.append(t)
        else:
            tries[t] = tries.get(t, 0) + 1
    return done


def start_autosave(s, interval: float = 60.0) -> threading.Thread:
    """Background thread for the dashboard: every `interval` s, save charts of newly finished trades."""
    from live import journal

    def loop():
        tries: dict = {}
        while True:
            try:
                for t in save_finished(s, journal.read_all(s), tries=tries):
                    print(f"[shots] saved charts for #{t}")
            except Exception as exc:                   # noqa: BLE001
                print(f"[shots] autosave error: {exc}")
            threading.Event().wait(interval)

    th = threading.Thread(target=loop, name="shot-autosave", daemon=True)
    th.start()
    return th


def make_shots(s, ticket: int, pair: dict | None = None, mt5=None, force: bool = False) -> dict:
    """Render the missing snapshots of one trade. Returns {kind: path or None, "closed": bool | None}."""
    from datetime import timedelta

    from dashboard.overlay import snr1_overlay
    from feeds.mt5_data import _rates_to_df
    if mt5 is None:
        import MetaTrader5 as mt5
        if not mt5.initialize():
            return {k: None for k in KINDS}
    out = {k: shot_path(s, ticket, k) for k in KINDS}

    closed = True if pair and pair.get("closed") else None

    def result():
        return {**{k: (out[k] if out[k].exists() else None) for k in KINDS}, "closed": closed}

    need = [k for k in KINDS if force or not out[k].exists()]
    if not need:
        return result()
    tr = trade_from_mt5(mt5, ticket, pair)
    if tr is None:
        return result()
    closed = bool(closed or tr["closed"])
    if not closed:
        need = [k for k in need if k == "entry"]       # no exit chart while the trade is open
    if not need or tr["stop"] is None:
        return result()
    point = mt5.symbol_info(s.SYMBOL).point
    end = (tr["exits"][-1][0] if tr["exits"] else tr["entry_time"]) + timedelta(hours=3)
    start = tr["entry_time"] - timedelta(days=4)
    utc = lambda ts: ts.tz_localize("UTC").to_pydatetime()      # MT5 reads naive datetimes as local time
    m5 = _rates_to_df(mt5.copy_rates_range(s.SYMBOL, mt5.TIMEFRAME_M5, utc(start), utc(end)), point)
    if not len(m5):
        return result()
    e = int(m5.index.searchsorted(tr["entry_time"], side="right"))       # bars up to the entry bar
    seen = m5.iloc[:e]                                                   # last row = entry bar (forming)
    ov = snr1_overlay(seen, s, (pair or {}).get("line")) if s.STRATEGY in ("snr1", "snr1.1", "tl1") else None
    if "entry" in need:
        render(seen.iloc[-90:], tr, "entry", out["entry"], ov)
    if "exit" in need and tr["exits"]:
        x = int(m5.index.searchsorted(tr["exits"][-1][0], side="right"))
        win = m5.iloc[max(0, e - 50): x + 20]
        render(win, tr, "exit", out["exit"], exit_overlay(ov, m5.iloc[: x + 20]))
    return result()

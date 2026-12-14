"""Backtest report: summary.txt, trades.csv, equity.png."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from core.clock import server_to_kl  # noqa: E402


def _max_drawdown_pct(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    return float(((equity - peak) / peak).min() * -100)


def _longest_losing_streak(rs) -> int:
    best = cur = 0
    for r in rs:
        cur = cur + 1 if r < 0 else 0
        best = max(best, cur)
    return best


def summarize(res) -> str:
    rs = [t.r for t in res.trades]
    n = len(rs)
    wins = sum(1 for r in rs if r > 0)
    lines = [
        "XAUUSD liquidity-sweep backtest",
        "=" * 40,
        f"Days: {len(res.bias_days)}   bias: {dict(Counter(res.bias_days.values()))}",
        f"Trades: {n}",
        f"Win rate: {100 * wins / n:.1f}%" if n else "Win rate: n/a",
        f"Average R: {sum(rs) / n:.2f}" if n else "Average R: n/a",
        f"Total R: {sum(rs):.2f}",
        f"Net P&L: {res.equity.iloc[-1] - res.start_balance:.2f} "
        f"(start {res.start_balance:.2f}, end {res.equity.iloc[-1]:.2f})" if len(res.equity) else "Net P&L: 0",
        f"Max drawdown: {_max_drawdown_pct(res.equity):.1f}%",
        f"Longest losing streak: {_longest_losing_streak(rs)}",
        "",
        "By market type:",
    ]
    for label, flag in (("normal (5M entry)", False), ("fast (1M entry)", True)):
        sub = [t.r for t in res.trades if t.fast == flag]
        avg = f"{sum(sub) / len(sub):.2f}R avg" if sub else "-"
        lines.append(f"  {label}: {len(sub)} trades, {avg}")
    slots = sorted({t.slot for t in res.trades})
    if len(slots) > 1:
        names = {"both": "SNR1", "zb": "zone bounce"}
        lines += ["", "By slot:"]
        for k in slots:
            sub = [t.r for t in res.trades if t.slot == k]
            w = sum(1 for r in sub if r > 0)
            lines.append(f"  {names.get(k, k)}: {len(sub)} trades, {100 * w / len(sub):.0f}% win, "
                         f"{sum(sub):.1f}R total")
    lines += ["", "By entry hour (Kuala Lumpur):"]
    by_hour: dict[int, list] = {}
    for t in res.trades:
        by_hour.setdefault(server_to_kl(t.opened).hour, []).append(t.r)
    for h in sorted(by_hour):
        sub = by_hour[h]
        lines.append(f"  {h:02d}:00  {len(sub)} trades, {sum(sub) / len(sub):.2f}R avg")
    lines += ["", "Skipped setups (reason: count):"]
    for reason, c in Counter(k.reason for k in res.skips).most_common():
        lines.append(f"  {reason}: {c}")
    return "\n".join(lines) + "\n"


def write_report(res, out_dir: Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.txt").write_text(summarize(res), encoding="utf-8")
    pd.DataFrame([asdict(t) for t in res.trades]).to_csv(out / "trades.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 4))
    if len(res.equity):
        ax.plot(res.equity.index, res.equity.values, color="#d4a017")
    ax.set_title("Equity (account currency)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "equity.png", dpi=110)
    plt.close(fig)
    return out

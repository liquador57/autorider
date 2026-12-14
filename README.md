<div align="center">

# 🚨🚨🚨 THIS IS NOT FINANCIAL ADVICE 🚨🚨🚨

# ⛔ NOT FINANCIAL ADVICE ⛔
# ⛔ NOT INVESTMENT ADVICE ⛔
# ⛔ NOT TRADING SIGNALS ⛔

</div>

```text
███╗   ██╗ ██████╗ ████████╗
████╗  ██║██╔═══██╗╚══██╔══╝
██╔██╗ ██║██║   ██║   ██║
██║╚██╗██║██║   ██║   ██║
██║ ╚████║╚██████╔╝   ██║
╚═╝  ╚═══╝ ╚═════╝    ╚═╝
   F I N A N C I A L   A D V I C E
```

> [!CAUTION]
> ## READ THIS BEFORE ANYTHING ELSE
>
> - **Nothing in this repository is financial, investment or trading advice.** Not the code, not the docs, not the results, not the comments.
> - **I am not a licensed financial adviser.** This is a personal hobby and learning project.
> - **Nothing here tells you to buy, sell or hold anything.**
> - **You can lose ALL of your money.** Leveraged gold and forex trading can wipe out an account fast.
> - **Past, backtested or simulated results do NOT predict future results.**
> - **Do NOT use this with real money.** If you do anyway, every loss is yours alone.
> - **Expect mistakes and bugs.** It comes with no warranty of any kind.
> - **Need advice? Talk to a licensed financial adviser in your country.**
>
> Full text: [DISCLAIMER.md](DISCLAIMER.md)

# Autorider

A Python bot that trades gold (XAUUSD) on a MetaTrader 5 **demo** account, with a backtester and a local dashboard.

## ⚠️ The strategy loses money in long tests

| Test of SNR1 (the main strategy), costs included | Trades | Result |
|---|---|---|
| Mar 2021 to Nov 2026 | 1,545 | **−518R** |
| 2021 to 2025 | | **Every single year negative** |
| 2026 only | | +41R |

R is the amount risked on one trade, so −518R means losing 518 times that amount.

The pages in `docs/` show only 2026 periods, which were the good ones, and the settings were tuned on 2026 data. Don't read them as proof that it works. **It is not a money maker.**

## What's inside

- **Live engine:** places and manages orders through MT5. It refuses to run on a real account by default. Please leave it that way.
- **Strategies:** SNR1 (5M trendline break, pullback, engulfing candle), SNR1.1 (adds zone bounce), TL1, and a liquidity sweep.
- **Backtester:** includes spread, slippage and swap, and replays unclear bars tick by tick.
- **Dashboard:** local page with status, setup progress and entry/exit charts.
- **Optional:** Telegram alerts, a daily bias read by Gemini, and a read-only MT5 MCP server.
- **Research scripts:** the many ideas that were tested, most of which failed.

## Setup (Windows, Python 3.11, MetaTrader 5)

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
```

`.env.example` sets `STRATEGY=snr1`. Log MT5 in to a **demo** account.

| Command | What it does |
|---|---|
| `.venv\Scripts\python.exe run_backtest.py --help` | Backtest options |
| `.venv\Scripts\python.exe run_dashboard.py` | Dashboard at http://127.0.0.1:8080 |
| `start_bot.bat` | MT5, bot and dashboard together. **This places orders on the logged-in demo account.** |
| `.venv\Scripts\python.exe -m pytest` | Tests |

No price data is included. Settings live in `config.py`.

Sister project: [Backrider](https://github.com/liquador57/backrider), a bar replay app for practice.

---

<div align="center">

# 🚨 ONE MORE TIME: THIS IS NOT FINANCIAL ADVICE 🚨

**Learning project only. Don't trade real money with it. You can lose everything.**

</div>

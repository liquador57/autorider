@echo off
rem One-click start: MetaTrader 5 -> bot (demo) -> dashboard -> browser.
rem Safe to double-click twice: a second bot or dashboard refuses to start.
cd /d "%~dp0"
title XAUUSD sweep bot launcher

tasklist /FI "IMAGENAME eq terminal64.exe" | find /I "terminal64.exe" >nul
if errorlevel 1 (
    echo Starting MetaTrader 5...
    start "" "C:\Program Files\MetaTrader 5\terminal64.exe"
    echo Waiting 20 seconds for MT5 to log in...
    timeout /t 20 /nobreak >nul
)

start "XAUUSD sweep bot (DEMO) - close this window or press Ctrl+C to stop" cmd /k ".venv\Scripts\python.exe -u run_live.py"
start "XAUUSD sweep bot dashboard" /min cmd /k ".venv\Scripts\python.exe run_dashboard.py"
timeout /t 5 /nobreak >nul
start "" http://127.0.0.1:8080
exit

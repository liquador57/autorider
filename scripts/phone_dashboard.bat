@echo off
rem Share the dashboard with YOUR Tailscale devices only (phone), over HTTPS.
rem The dashboard itself stays on 127.0.0.1:8080 - nothing is opened to Wi-Fi or the internet.
rem Needs: Tailscale installed + logged in on this PC and on the phone (same account).
rem Run once; it keeps working after reboots. Undo with:  tailscale serve reset

set "TS=tailscale"
where tailscale >nul 2>&1
if errorlevel 1 set "TS=%ProgramFiles%\Tailscale\tailscale.exe"
if not exist "%TS%" if not "%TS%"=="tailscale" (
    echo Tailscale is not installed. Get it from https://tailscale.com/download and log in first.
    pause
    exit /b 1
)
"%TS%" status >nul 2>&1
if errorlevel 1 (
    echo Tailscale is installed but not logged in. Click the Tailscale tray icon and log in, then run this again.
    pause
    exit /b 1
)
"%TS%" serve --bg 8080
echo.
echo Open the https://....ts.net address shown above on your phone (Tailscale app switched on).
"%TS%" serve status
pause

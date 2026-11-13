@echo off
chcp 65001 >nul
cd /d "%~dp0"
title J280 Furuta Neural Studio (2Mbps Binary Telemetry)

echo ============================================================
echo   J280 Furuta Neural Studio - High-Speed 2Mbps Binary UI
echo ============================================================
echo.

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" tools\gui_tuner.py %*
) else (
    python tools\gui_tuner.py %*
)

if errorlevel 1 (
    echo.
    echo [ERROR] GUI exited with an error. Check Python and pyserial installation.
    pause
)

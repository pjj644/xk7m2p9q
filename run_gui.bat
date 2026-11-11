@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul 2>nul
cd /d "%~dp0"
title J280 Realtime Workbench - Mode 2 Target Control

set "PY_EXE="
if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
    goto :LAUNCH
)

where python >nul 2>nul
if %ERRORLEVEL% equ 0 (
    set "PY_EXE=python"
    goto :LAUNCH
)

echo [ERROR] Python not found! Please install Python 3.8+ and add it to PATH.
pause
exit /b 1

:LAUNCH
if not exist "tools\gui_tuner.html" (
    echo [ERROR] Missing tools\gui_tuner.html. Restore the frontend file first.
    pause
    exit /b 1
)
echo ========================================================================
echo   J280 姿态控制系统 - HTML5 实时波形与在线调参工作台
echo   正在启动本地串口服务与独立桌面窗口 (tools\gui_tuner.html)...
echo   Mode 2: 自定义角度 / 默认 0 度 / SW2 每次目标 +5 度
echo ========================================================================
"%PY_EXE%" "%~dp0tools\gui_tuner.py" %*
set "GUI_EXIT_CODE=%ERRORLEVEL%"
if %GUI_EXIT_CODE% neq 0 (
    echo.
    echo [ERROR] Application exited with error code %GUI_EXIT_CODE%.
    pause
)
exit /b %GUI_EXIT_CODE%

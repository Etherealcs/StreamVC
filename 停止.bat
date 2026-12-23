@echo off
rem Stop the service and free the graphics memory.
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
.venv\Scripts\python.exe app\launch.py stop
if not defined CI timeout /t 3 >nul

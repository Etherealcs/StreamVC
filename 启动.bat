@echo off
rem Start the service in the background and open its window. Installs on the first run.
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
if exist voice_models\deps goto start
call install.bat || exit /b 1
:start
.venv\Scripts\python.exe app\launch.py start %* && exit /b 0
if not defined CI pause
exit /b 1

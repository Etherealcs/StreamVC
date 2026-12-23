@echo off
rem Make a new expressive voice from a description, see app/voice_design.py.
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
.venv\Scripts\python.exe app\voice_design.py %*

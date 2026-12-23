@echo off
rem From a fresh copy to a working assistant. Safe to run again: what is there is kept.
rem   install.bat            speech models and characters, about 1 GB; everything else
rem                          can be downloaded on the settings page
rem   install.bat voices     also the expressive voices, about 11 GB (NVIDIA card)
rem   install.bat llm        also Ollama, if it is missing, and the default language model
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set "PATH=%PATH%;%CD%\voice_models\tools\uv"
where uv >nul 2>nul && goto ready
echo == uv
powershell -NoProfile -ExecutionPolicy Bypass -Command "$env:UV_UNMANAGED_INSTALL = Join-Path (Get-Location) 'voice_models\tools\uv'; Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression"
where uv >nul 2>nul || goto failed
:ready
if exist .venv\Scripts\python.exe goto packages
uv venv --python 3.10 .venv || goto failed
:packages
echo == packages
uv pip install --python .venv\Scripts\python.exe -r requirements.txt faiss-cpu==1.8.0 || goto failed
echo == models
.venv\Scripts\python.exe app\voice_setup.py %* || goto failed
exit /b 0
:failed
echo.
echo Installation failed. See the message above, then run this file again.
if not defined CI pause
exit /b 1

@echo off
rem Double-click to start the NCM web UI. Close this window to stop it.
title NCM
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The Python environment .venv was not found in %~dp0
  echo Set it up first: python -m venv .venv  then install the requirements.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" ui\server.py %*
if errorlevel 1 pause

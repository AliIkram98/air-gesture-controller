@echo off
setlocal
cd /d "%~dp0"
title Air-Gesture Controller

rem Pick a Python launcher
set "PY=py -3"
py -3 --version >nul 2>&1 || set "PY=python"
%PY% --version >nul 2>&1 || (
  echo Python 3 was not found. Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  pause
  exit /b 1
)

rem First run: create a private environment and install the packages
if not exist ".venv\Scripts\python.exe" (
  echo [setup] Creating virtual environment...
  %PY% -m venv .venv || (pause & exit /b 1)
)
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r requirements.txt || (
  echo [error] Package install failed. Check your internet connection and try again.
  pause
  exit /b 1
)

echo.
echo  Starting... Click your video once, then use the gestures. Press q in the camera window to quit.
echo.
".venv\Scripts\python.exe" main.py %*
pause

@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo Python 3.9 or newer was not found.
  echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH", then run this again.
  pause
  exit /b 1
)
if not exist .venv\Scripts\python.exe (
  echo Creating a private Python environment in .venv ...
  python -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --quiet --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
  echo Could not install the requirements. Check your internet connection and try again.
  pause
  exit /b 1
)
if not exist .venv\.gpu_checked (
  python -m visionbench setup
  echo done> .venv\.gpu_checked
)
python -m visionbench run %*
pause

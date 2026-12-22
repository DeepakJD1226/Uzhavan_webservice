@echo off
setlocal
set PYTHONUTF8=1
set ORT_DISABLE_TELEMETRY=1
set HF_HUB_DISABLE_TELEMETRY=1
cd /d "%~dp0"
py -3.11 --version >nul 2>&1
if not errorlevel 1 (
  py -3.11 -m venv .venv
) else (
  py -3.12 --version >nul 2>&1
  if errorlevel 1 (
    echo Install Python 3.11 or 3.12 from python.org, then run this file again.
    pause
    exit /b 1
  )
  py -3.12 -m venv .venv
)
if errorlevel 1 goto failed
.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto failed
.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto failed
.venv\Scripts\python.exe -m pip install -r requirements-models.txt
if errorlevel 1 goto failed
if not exist .env copy .env.example .env >nul
.venv\Scripts\python.exe scripts\migrate_settings.py
if errorlevel 1 goto failed
.venv\Scripts\python.exe scripts\download_models.py --all --llm
if errorlevel 1 goto failed
.venv\Scripts\python.exe scripts\doctor.py
if errorlevel 1 goto failed
echo.
echo Setup finished. Double-click START_WINDOWS.bat
pause
exit /b 0
:failed
echo.
echo Setup failed. Read the error above. Do not continue until it is fixed.
pause
exit /b 1

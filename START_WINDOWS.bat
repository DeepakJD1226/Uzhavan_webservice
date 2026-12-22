@echo off
setlocal
set PYTHONUTF8=1
set ORT_DISABLE_TELEMETRY=1
set HF_HUB_DISABLE_TELEMETRY=1
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run SETUP_WINDOWS.bat first.
  pause
  exit /b 1
)
echo Open http://127.0.0.1:8000 in your browser after the server starts.
echo Press Ctrl+C here to stop the app.
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause

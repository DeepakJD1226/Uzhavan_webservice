@echo off
setlocal
set PYTHONUTF8=1
set ORT_DISABLE_TELEMETRY=1
set HF_HUB_DISABLE_TELEMETRY=1
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo No environment found. Run SETUP_WINDOWS.bat first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -c "import sys; assert sys.version_info[:2] in ((3,11),(3,12)), 'Use a Python 3.11 or 3.12 environment'"
if errorlevel 1 goto failed
.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto failed
.venv\Scripts\python.exe -m pip install -r requirements-models.txt
if errorlevel 1 goto failed
.venv\Scripts\python.exe scripts\migrate_settings.py
if errorlevel 1 goto failed
.venv\Scripts\python.exe scripts\download_models.py --plant --tts
if errorlevel 1 goto failed
.venv\Scripts\python.exe scripts\doctor.py
if errorlevel 1 goto failed
echo Update complete. Run START_WINDOWS.bat and refresh the browser with Ctrl+F5.
pause
exit /b 0
:failed
echo Update failed. Read the error above. Keep this window open to copy the message.
echo For missing older models, run .venv\Scripts\python.exe scripts\download_models.py --all
pause
exit /b 1

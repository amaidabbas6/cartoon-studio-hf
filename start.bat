@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo First run: setting up...
  python -m venv .venv
  .venv\Scripts\python -m pip install -r requirements.txt
)
rem Close an older copy of this app that may still be running, so the newest version opens
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 5001 -State Listen -EA SilentlyContinue | ForEach-Object { $p = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $_.OwningProcess); if ($p.CommandLine -like '*app.py*') { Stop-Process -Id $p.ProcessId -Force } }"
echo Opening Cartoon Studio HF at http://127.0.0.1:5001  (close this window to stop)
.venv\Scripts\python app.py
pause

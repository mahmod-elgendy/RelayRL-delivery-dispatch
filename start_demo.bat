@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv || goto :fail
)
".venv\Scripts\python.exe" -c "import streamlit, torch, stable_baselines3" >nul 2>&1 || ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :fail
echo Starting RelayRL at http://localhost:8501  - press Ctrl+C to stop
".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost --server.headless false
goto :eof
:fail
echo Setup failed. Check that Python 3.11 is installed.
pause

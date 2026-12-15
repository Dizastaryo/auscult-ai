@echo off
chcp 65001 >nul
rem One-time setup: a Python environment in .venv with everything the server needs.
cd /d "%~dp0"
python --version || (echo Python 3.10-3.12 is needed: https://www.python.org/downloads/ & pause & exit /b 1)
python -m venv .venv || goto :error
.venv\Scripts\python -m pip install --upgrade pip || goto :error
.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cpu torch || goto :error
.venv\Scripts\python -m pip install -e ml -e backend || goto :error
echo.
echo Done. Start the server with start-server.bat
pause
exit /b 0
:error
echo.
echo Setup failed: see the messages above.
pause
exit /b 1

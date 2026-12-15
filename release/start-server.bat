@echo off
chcp 65001 >nul
rem The server: models from .\models, settings from .\.env, database and recordings in .\data
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Run setup.bat first & pause & exit /b 1)
set MODELS_DIR=%~dp0models
set DATA_DIR=%~dp0data
.venv\Scripts\python -m uvicorn heartapi.app:app --host 0.0.0.0 --port 8000
pause

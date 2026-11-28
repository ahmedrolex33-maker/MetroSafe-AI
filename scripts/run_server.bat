@echo off
chcp 65001 >nul
cd /d "%~dp0\.."

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found. Run scripts\setup_env.bat first!
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat
set METROSAFE_ROOT=.

echo ======================================================================
echo   Starting MetroSafe AI FastAPI Server on http://127.0.0.1:8000
echo   - Live Dashboard : http://127.0.0.1:8000/
echo   - Swagger Docs   : http://127.0.0.1:8000/docs
echo   - WebSocket Feed : ws://127.0.0.1:8000/ws/alerts
echo ======================================================================

uvicorn api.main:app --host 0.0.0.0 --port 8000
pause

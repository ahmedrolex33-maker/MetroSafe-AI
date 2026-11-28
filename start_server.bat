@echo off
chcp 65001 >nul
cd /d "%~dp0"
set METROSAFE_ROOT=.

echo ============================================================
echo  Starting MetroSafe AI Server...
echo  Dashboard : http://localhost:8000
echo  Swagger   : http://localhost:8000/docs
echo  Press Ctrl+C in this window to stop the server.
echo ============================================================
echo.

".venv\Scripts\python.exe" -m uvicorn api.main:app --host 0.0.0.0 --port 8000
pause

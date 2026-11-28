@echo off
chcp 65001 >nul
echo ======================================================================
echo   MetroSafe AI - Windows Environment Setup (V2.2 FastAPI + 6 Models)
echo ======================================================================
cd /d "%~dp0\.."

if not exist ".venv" (
    echo [1/5] Creating Python virtual environment (.venv)...
    python -m venv .venv
) else (
    echo [1/5] Virtual environment (.venv) already exists.
)

call .venv\Scripts\activate.bat

echo [2/5] Upgrading pip...
python -m pip install --upgrade pip

echo [3/5] Checking NVIDIA GPU for PyTorch...
nvidia-smi >nul 2>&1
if %errorlevel%==0 (
    echo NVIDIA GPU detected! Installing PyTorch with CUDA 12.1 + onnxruntime-gpu...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    pip install -r requirements.txt
    pip install onnxruntime-gpu
) else (
    echo No NVIDIA GPU detected. Installing CPU PyTorch + requirements...
    pip install torch torchvision
    pip install -r requirements.txt
)

echo [4/5] Creating .env and runtime output directories...
if not exist ".env" copy ".env.example" ".env" >nul
if not exist "outputs\unified_runtime\snapshots" mkdir "outputs\unified_runtime\snapshots"
if not exist "outputs\api_uploads" mkdir "outputs\api_uploads"

echo [5/5] Verifying MetroSafe Runtime & Artifacts...
python -c "from api.config import configure_runtime_environment; configure_runtime_environment(); from api.runtime_service import MetroSafeRuntimeService; svc = MetroSafeRuntimeService(); svc.initialize(); import json; print(json.dumps(svc.health(), indent=2))"

echo ======================================================================
echo   Setup Complete! Run scripts\run_server.bat to start FastAPI.
echo ======================================================================
pause

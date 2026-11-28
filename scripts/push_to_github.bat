@echo off
chcp 65001 >nul
cd /d "%~dp0\.."

echo ======================================================================
echo   MetroSafe AI - GitHub Sync & Push (ahmedrolex33-maker/MetroSafe-AI)
echo ======================================================================

where git >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Git is not installed! Download from https://git-scm.com/download/win
    pause
    exit /b 1
)

if not exist ".git" (
    echo [1/6] Initializing Git repository...
    git init
    git branch -M main
) else (
    echo [1/6] Git repository already initialized.
)

echo [2/6] Configuring Git author (Ahmed elsayed elbaz / ahmedrolex33@gmail.com)...
git config user.name "Ahmed elsayed elbaz"
git config user.email "ahmedrolex33@gmail.com"

echo [3/6] Setting remote origin -> https://github.com/ahmedrolex33-maker/MetroSafe-AI.git
git remote remove origin >nul 2>&1
git remote add origin https://github.com/ahmedrolex33-maker/MetroSafe-AI.git

echo [4/6] Checking for files larger than 95MB (GitHub limit is 100MB)...
powershell -NoProfile -Command "$big = Get-ChildItem -Recurse -File -ErrorAction SilentlyContinue | Where-Object { $_.FullName -notmatch '\\(\.git|\.venv|data|runs|outputs|archive)\\' -and $_.Length -gt 95MB }; if ($big) { Write-Host '[WARNING] Files > 95MB found (add to .gitignore or Git LFS):' -ForegroundColor Red; $big | Select-Object FullName, @{N='MB';E={[math]::Round($_.Length/1MB,2)}} | Format-Table; exit 1 } else { Write-Host 'OK: No oversized files found.' -ForegroundColor Green }"
if %errorlevel% neq 0 (
    pause
    exit /b 1
)

echo [5/6] Staging clean project files (respecting .gitignore)...
git add .
git status --short

echo.
set /p COMMIT_MSG="Enter commit message (press Enter for default): "
if "%COMMIT_MSG%"=="" set COMMIT_MSG=feat: MetroSafe AI V2.2 FastAPI backend, WebSockets, and 6 audited modules

git commit -m "%COMMIT_MSG%"

echo [6/6] Pushing to GitHub (main)...
git push -u origin main

echo ======================================================================
echo   Done! Visit: https://github.com/ahmedrolex33-maker/MetroSafe-AI
echo ======================================================================
pause

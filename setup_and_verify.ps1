param(
    [string]$ProjectRoot = ""
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
    if (-not [string]::IsNullOrWhiteSpace($PSScriptRoot)) {
        $ProjectRoot = $PSScriptRoot
    } else {
        $ProjectRoot = (Get-Location).Path
    }
}

function Write-Section([string]$Title) {
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host " $Title" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
}

function Write-Ok([string]$Msg)   { Write-Host "[OK]   $Msg" -ForegroundColor Green }
function Write-Info([string]$Msg) { Write-Host "[INFO] $Msg" -ForegroundColor Gray }
function Write-Warn([string]$Msg) { Write-Host "[WARN] $Msg" -ForegroundColor Yellow }
function Write-Err([string]$Msg)  { Write-Host "[ERR]  $Msg" -ForegroundColor Red }

function Move-MergeDirectory {
    param(
        [string]$SourceDir,
        [string]$DestDir
    )
    if (-not (Test-Path -LiteralPath $SourceDir)) { return }
    if (-not (Test-Path -LiteralPath $DestDir)) {
        New-Item -ItemType Directory -Path $DestDir -Force | Out-Null
    }
    Get-ChildItem -LiteralPath $SourceDir -Force | ForEach-Object {
        $targetPath = Join-Path $DestDir $_.Name
        if ($_.PSIsContainer -and (Test-Path -LiteralPath $targetPath)) {
            Move-MergeDirectory -SourceDir $_.FullName -DestDir $targetPath
            if ((Get-ChildItem -LiteralPath $_.FullName -Force | Measure-Object).Count -eq 0) {
                Remove-Item -LiteralPath $_.FullName -Force
            }
        } elseif (-not (Test-Path -LiteralPath $targetPath)) {
            Move-Item -LiteralPath $_.FullName -Destination $targetPath
        } else {
            Write-Warn "Skipped existing item (not overwritten): $targetPath"
        }
    }
}

function Remove-IfEmpty {
    param([string]$DirPath)
    if (Test-Path -LiteralPath $DirPath) {
        $remaining = Get-ChildItem -LiteralPath $DirPath -Force
        if (($remaining | Measure-Object).Count -eq 0) {
            Remove-Item -LiteralPath $DirPath -Force
            Write-Ok "Removed empty intermediate folder: $(Split-Path $DirPath -Leaf)"
        } else {
            Write-Warn "Kept non-empty folder for safety: $(Split-Path $DirPath -Leaf)"
        }
    }
}

if (-not (Test-Path -LiteralPath $ProjectRoot)) {
    Write-Err "PROJECT_ROOT not found: $ProjectRoot"
    exit 1
}

Push-Location -LiteralPath $ProjectRoot
try {
    Write-Section "Phase 1: File & Folder Restructuring"
    Write-Info "PROJECT_ROOT: $ProjectRoot"

    # 1. Group api/ package
    $apiDir = Join-Path $ProjectRoot "api"
    if (-not (Test-Path -LiteralPath $apiDir)) {
        New-Item -ItemType Directory -Path $apiDir -Force | Out-Null
        Write-Ok "Created api/ directory"
    }

    $backendFiles = @(
        "__init__.py",
        "config.py",
        "database.py",
        "main.py",
        "runtime_service.py",
        "schemas.py",
        "stream_manager.py",
        "ws_manager.py"
    )

    foreach ($file in $backendFiles) {
        $src = Join-Path $ProjectRoot $file
        $dst = Join-Path $apiDir $file
        if (Test-Path -LiteralPath $src) {
            if (-not (Test-Path -LiteralPath $dst)) {
                Move-Item -LiteralPath $src -Destination $dst
                Write-Ok "Moved $file -> api\$file"
            } else {
                Write-Warn "api\$file already exists; kept root $file untouched"
            }
        }
    }

    $rootStatic = Join-Path $ProjectRoot "static"
    $apiStatic  = Join-Path $apiDir "static"
    if (Test-Path -LiteralPath $rootStatic) {
        Move-MergeDirectory -SourceDir $rootStatic -DestDir $apiStatic
        Remove-IfEmpty -DirPath $rootStatic
        Write-Ok "Consolidated static/ -> api\static\"
    }

    # 2. Organize code/ and models/ from Google Drive temporary folders (code-*, models-*)
    $codeTarget   = Join-Path $ProjectRoot "code"
    $modelsTarget = Join-Path $ProjectRoot "models"

    Get-ChildItem -LiteralPath $ProjectRoot -Directory -Filter "code-*" | ForEach-Object {
        $nestedCode = Join-Path $_.FullName "code"
        if (Test-Path -LiteralPath $nestedCode) {
            Move-MergeDirectory -SourceDir $nestedCode -DestDir $codeTarget
            Remove-IfEmpty -DirPath $nestedCode
        } else {
            Move-MergeDirectory -SourceDir $_.FullName -DestDir $codeTarget
        }
        Remove-IfEmpty -DirPath $_.FullName
        Write-Ok "Organized code/ from $($_.Name)"
    }

    Get-ChildItem -LiteralPath $ProjectRoot -Directory -Filter "models-*" | ForEach-Object {
        $nestedModels = Join-Path $_.FullName "models"
        if (Test-Path -LiteralPath $nestedModels) {
            Move-MergeDirectory -SourceDir $nestedModels -DestDir $modelsTarget
            Remove-IfEmpty -DirPath $nestedModels
        } else {
            Move-MergeDirectory -SourceDir $_.FullName -DestDir $modelsTarget
        }
        Remove-IfEmpty -DirPath $_.FullName
        Write-Ok "Organized models/ from $($_.Name) (weights untouched)"
    }

    $kitDir = Join-Path $ProjectRoot "MetroSafe_FastAPI_GitHub_Kit_V2_2"
    if (Test-Path -LiteralPath $kitDir) {
        Remove-IfEmpty -DirPath $kitDir
    }

    # 3. Create runtime directories and .env
    $runtimeDirs = @(
        "outputs\unified_runtime\snapshots",
        "outputs\api_uploads",
        "archive"
    )
    foreach ($relDir in $runtimeDirs) {
        $fullDir = Join-Path $ProjectRoot $relDir
        if (-not (Test-Path -LiteralPath $fullDir)) {
            New-Item -ItemType Directory -Path $fullDir -Force | Out-Null
            Write-Ok "Created $relDir"
        }
    }

    $envExample = Join-Path $ProjectRoot ".env.example"
    $envFile    = Join-Path $ProjectRoot ".env"
    if (-not (Test-Path -LiteralPath $envFile)) {
        if (Test-Path -LiteralPath $envExample) {
            Copy-Item -LiteralPath $envExample -Destination $envFile
            Write-Ok "Copied .env.example -> .env"
        } else {
            Set-Content -LiteralPath $envFile -Value "METROSAFE_ROOT=." -Encoding UTF8
            Write-Warn ".env.example not found; created .env with METROSAFE_ROOT=."
        }
    }

    $envLines = Get-Content -LiteralPath $envFile -Encoding UTF8
    $foundRootKey = $false
    $updatedEnvLines = foreach ($line in $envLines) {
        if ($line -match '^\s*METROSAFE_ROOT\s*=') {
            $foundRootKey = $true
            "METROSAFE_ROOT=."
        } else {
            $line
        }
    }
    if (-not $foundRootKey) {
        $updatedEnvLines += "METROSAFE_ROOT=."
    }
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllLines($envFile, $updatedEnvLines, $utf8NoBom)
    Write-Ok "Verified METROSAFE_ROOT=. in .env"

    # 4. Move root .zip files to archive/ and update .gitignore
    $archiveDir = Join-Path $ProjectRoot "archive"
    Get-ChildItem -LiteralPath $ProjectRoot -File -Filter "*.zip" | ForEach-Object {
        $dstZip = Join-Path $archiveDir $_.Name
        if (-not (Test-Path -LiteralPath $dstZip)) {
            Move-Item -LiteralPath $_.FullName -Destination $dstZip
            Write-Ok "Archived $($_.Name) -> archive\$($_.Name)"
        } else {
            Write-Warn "archive\$($_.Name) already exists; skipped"
        }
    }

    $gitignorePath = Join-Path $ProjectRoot ".gitignore"
    $requiredIgnores = @(
        ".venv/",
        "__pycache__/",
        ".env",
        "outputs/",
        "data/",
        "runs/",
        "archive/",
        "*.mp4",
        "*.avi",
        "*.zip",
        "*.db",
        "/yolo11s.pt",
        "/yolo11n-pose.pt",
        "Abandoned Luggage/",
        "AnomalyHarassment/",
        "CrowdAnalytics/",
        "Fall  Possible Fainting/",
        "Fire & Smoke/",
        "PhysicalAltercation/",
        "MetroSafe_All_Notebooks_Audited_V2/"
    )

    $existingIgnores = @()
    if (Test-Path -LiteralPath $gitignorePath) {
        $existingIgnores = Get-Content -LiteralPath $gitignorePath -Encoding UTF8
    }

    $missingIgnores = $requiredIgnores | Where-Object { $existingIgnores -notcontains $_ }
    if ($missingIgnores.Count -gt 0) {
        $finalIgnores = @($existingIgnores) + @("", "# MetroSafe Runtime & Local Datasets") + @($missingIgnores)
        [System.IO.File]::WriteAllLines($gitignorePath, $finalIgnores, $utf8NoBom)
        Write-Ok "Updated .gitignore with $($missingIgnores.Count) entries"
    } else {
        Write-Ok ".gitignore already contains all required exclusions"
    }

    Write-Section "Phase 2: Virtual Environment & Dependencies"
    $venvDir = Join-Path $ProjectRoot ".venv"
    $venvPy  = Join-Path $venvDir "Scripts\python.exe"

    if (-not (Test-Path -LiteralPath $venvPy)) {
        $py311Available = $false
        if (Get-Command py -ErrorAction SilentlyContinue) {
            try {
                $ver = & py -3.11 --version 2>&1
                if ($LASTEXITCODE -eq 0) { $py311Available = $true }
            } catch {}
        }

        if ($py311Available) {
            Write-Info "Creating .venv with Python 3.11 (py -3.11)..."
            & py -3.11 -m venv .venv
        } else {
            $sysVer = & python --version 2>&1
            Write-Info "Creating .venv with default python ($sysVer)..."
            & python -m venv .venv
        }
        Write-Ok "Created .venv"
    } else {
        Write-Ok "Using existing .venv"
    }

    Write-Info "Upgrading pip inside .venv..."
    & $venvPy -m pip install --upgrade pip

    $hasNvidiaGpu = $false
    $gpuName = "CPU Only"
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        try {
            $smiOut = & nvidia-smi --query-gpu=name --format=csv,noheader 2>$null
            if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($smiOut)) {
                $hasNvidiaGpu = $true
                $gpuName = ($smiOut | Select-Object -First 1).Trim()
            }
        } catch {}
    }

    $reqFile = Join-Path $ProjectRoot "requirements.txt"
    if ($hasNvidiaGpu) {
        Write-Ok "NVIDIA GPU detected: $gpuName (installing PyTorch CUDA 12.1 + onnxruntime-gpu)"
        & $venvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
        if (Test-Path -LiteralPath $reqFile) {
            & $venvPy -m pip install -r $reqFile
        } else {
            Write-Warn "requirements.txt not found in PROJECT_ROOT"
        }
        & $venvPy -m pip install onnxruntime-gpu
    } else {
        Write-Warn "No NVIDIA GPU detected via nvidia-smi (installing CPU PyTorch)"
        & $venvPy -m pip install torch torchvision
        if (Test-Path -LiteralPath $reqFile) {
            & $venvPy -m pip install -r $reqFile
        } else {
            Write-Warn "requirements.txt not found in PROJECT_ROOT"
        }
    }
    Write-Ok "Dependencies installation completed"

    Write-Section "Phase 3: Verification of 6 Models & FastAPI"
    $env:METROSAFE_ROOT = "."

    Write-Info "Running MetroSafeRuntimeService health check..."
    $healthCmd = "from api.config import configure_runtime_environment; configure_runtime_environment(); from api.runtime_service import MetroSafeRuntimeService; svc = MetroSafeRuntimeService(); svc.initialize(); import json; print(json.dumps(svc.health(), indent=2))"
    $healthJson = & $venvPy -c $healthCmd
    Write-Host $healthJson

    $healthReady = $false
    $allArtifactsTrue = $false
    try {
        $healthObj = $healthJson | ConvertFrom-Json
        if ($healthObj.status -eq "READY") { $healthReady = $true }
        if ($healthObj.artifacts) {
            $artifactVals = $healthObj.artifacts.PSObject.Properties | ForEach-Object { $_.Value }
            $allArtifactsTrue = ($artifactVals.Count -gt 0) -and (-not ($artifactVals -contains $false))
        }
    } catch {
        Write-Warn "Could not parse health() JSON output automatically."
    }

    Write-Info "Testing FastAPI app import (from api.main import app)..."
    $fastapiOk = $false
    try {
        & $venvPy -c "from api.main import app; print('FastAPI app loaded:', getattr(app, 'title', 'OK'))"
        if ($LASTEXITCODE -eq 0) { $fastapiOk = $true }
    } catch {
        Write-Err "FastAPI import failed."
    }

    Write-Section "Phase 4: Final Verification Report"
    $foldersToCheck = @("api", "code", "models", "scripts", "tests")
    Write-Host "1. Folder Structure:" -ForegroundColor White
    foreach ($folder in $foldersToCheck) {
        $exists = Test-Path -LiteralPath (Join-Path $ProjectRoot $folder)
        $status = if ($exists) { "FOUND" } else { "MISSING" }
        $color  = if ($exists) { "Green" } else { "Yellow" }
        Write-Host ("   - {0,-10} : {1}" -f "$folder/", $status) -ForegroundColor $color
    }

    Write-Host ""
    Write-Host "2. Compute & Environment (.venv):" -ForegroundColor White
    $procLabel = if ($hasNvidiaGpu) { "GPU CUDA 12.1 ($gpuName)" } else { "CPU" }
    Write-Host "   - Processor : $procLabel" -ForegroundColor Cyan
    Write-Host "   - Python    : $(& $venvPy --version 2>&1)" -ForegroundColor Cyan

    Write-Host ""
    Write-Host "3. Runtime Health & FastAPI:" -ForegroundColor White
    Write-Host ("   - Status READY        : {0}" -f $healthReady) -ForegroundColor $(if ($healthReady) { "Green" } else { "Red" })
    Write-Host ("   - All Artifacts True  : {0}" -f $allArtifactsTrue) -ForegroundColor $(if ($allArtifactsTrue) { "Green" } else { "Red" })
    Write-Host ("   - FastAPI Import OK   : {0}" -f $fastapiOk) -ForegroundColor $(if ($fastapiOk) { "Green" } else { "Red" })
}
finally {
    Pop-Location
}

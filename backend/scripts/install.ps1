# LEAD-AI: Automated Environment Setup & Dependency Installer for PowerShell
$BackendDir = Split-Path $PSScriptRoot -Parent
Set-Location $BackendDir

Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  LEAD-AI: Automated Environment Setup & Dependency Installer" -ForegroundColor Cyan
Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Check Python
try {
    $pythonVersion = & python --version 2>&1
    Write-Host "[Step 1/4] Found Python: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "[ERROR] Python was not found in your system PATH!" -ForegroundColor Red
    Write-Host "Please download Python 3.10, 3.11, or 3.12 from https://www.python.org/downloads/"
    Write-Host "Make sure to check the box: 'Add Python to PATH' during setup."
    Read-Host "Press Enter to exit..."
    exit 1
}

# 2. Virtual Environment
Write-Host "`n[Step 2/4] Setting up local virtual environment (.venv)..." -ForegroundColor Yellow
if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    & python -m venv .venv
    Write-Host "Virtual environment created successfully." -ForegroundColor Green
} else {
    Write-Host "Virtual environment already exists." -ForegroundColor Gray
}

# 3. Pip Upgrade
Write-Host "`n[Step 3/4] Upgrading pip..." -ForegroundColor Yellow
& .\.venv\Scripts\python.exe -m pip install --upgrade pip --quiet

# 4. Dependencies
Write-Host "`n[Step 4/4] Installing PyTorch (CPU) and project dependencies..." -ForegroundColor Yellow
Write-Host "This will take 1-3 minutes depending on your internet connection. Please wait..." -ForegroundColor Gray
& .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Verification
Write-Host "`nVerifying installation..." -ForegroundColor Yellow
& .\.venv\Scripts\python.exe -c "import torch, flask, mne, transformers; print('All critical libraries imported cleanly!')"

Write-Host "`n==============================================================" -ForegroundColor Cyan
Write-Host "  [SUCCESS] Environment setup is completely finished!" -ForegroundColor Green
Write-Host "  To launch the web application now, simply run:" -ForegroundColor White
Write-Host "     .\backend\scripts\run_demo.ps1" -ForegroundColor Yellow
Write-Host "==============================================================" -ForegroundColor Cyan
Read-Host "Press Enter to finish..."

@echo off
setlocal enabledelayedexpansion

pushd "%~dp0.."

echo ==============================================================
echo   LEAD-AI: Automated Environment Setup ^& Dependency Installer
echo ==============================================================
echo.

rem 1. Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found in your system PATH!
    echo.
    echo To fix this:
    echo   1. Download Python 3.10, 3.11, or 3.12 from https://www.python.org/downloads/
    echo   2. Run the installer and check the box: "Add Python to PATH"
    echo   3. Re-run this install.bat file.
    echo.
    popd
    pause
    exit /b 1
)

echo [Step 1/4] Found Python:
python --version
echo.

rem 2. Create virtual environment inside backend/.venv
echo [Step 2/4] Setting up local virtual environment (.venv)...
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment!
        popd
        pause
        exit /b 1
    )
    echo Virtual environment created successfully.
) else (
    echo Virtual environment already exists.
)
echo.

rem 3. Upgrade pip
echo [Step 3/4] Upgrading pip installer...
.\.venv\Scripts\python.exe -m pip install --upgrade pip --quiet
echo.

rem 4. Install dependencies
echo [Step 4/4] Installing PyTorch (CPU) and project dependencies...
echo This will take 1-3 minutes depending on your internet speed. Please wait...
echo.

.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo [WARNING] Some packages may have reported issues. Let's verify essential imports...
)

echo.
echo Verifying installation...
.\.venv\Scripts\python.exe -c "import torch, flask, mne, transformers; print('All critical libraries imported cleanly!')"
if errorlevel 1 (
    echo [ERROR] Verification failed. Please check the error messages above.
    popd
    pause
    exit /b 1
)

echo.
echo ==============================================================
echo   [SUCCESS] Environment setup is completely finished!
echo.
echo   To launch the web application now or anytime in the future,
echo   run: backend\scripts\run_demo.bat
echo ==============================================================
echo.
popd
pause

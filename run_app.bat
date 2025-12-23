@echo off
setlocal

echo ==========================================
echo   Urban Building Energy Predictor Setup
echo ==========================================

REM Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Python is not installed or not in PATH.
    pause
    exit /b
)

REM Create Virtual Environment if it doesn't exist
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate Virtual Environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Install Dependencies
echo Installing dependencies...
pip install -r requirements.txt

REM Check for Model Artifacts
if not exist "artifacts\models.pkl" (
    echo Model artifacts not found. Running training script...
    python train_model.py
)

REM Run Streamlit App
echo Starting Streamlit App...
python -m streamlit run app.py

pause

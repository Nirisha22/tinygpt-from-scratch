@echo off
title tinygpt - Train the Model
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo.
  echo   Python was not found on this computer.
  echo   Install it from https://www.python.org/downloads/
  echo   ^(tick "Add python.exe to PATH" during setup^), then run this again.
  echo.
  pause
  exit /b
)

echo.
echo   Making sure numpy is installed...
python -m pip install numpy --quiet
echo.
echo ==================================================
echo     Training tinygpt on  data\input.txt
echo ==================================================
echo.
echo   This takes a few minutes. Watch the "train" number
echo   fall - that is the model getting better at the text.
echo.
python train.py
echo.
echo ==================================================
echo   Done. The trained model is saved as  model.npz
echo   Now double-click  generate-text.bat  to write with it.
echo ==================================================
echo.
pause

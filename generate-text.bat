@echo off
title tinygpt - Generate Text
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

if not exist model.npz (
  echo.
  echo   No trained model found yet ^(model.npz is missing^).
  echo   Double-click  train-the-model.bat  first, then come back here.
  echo.
  pause
  exit /b
)

:loop
cls
echo ==================================================
echo     tinygpt  -  a GPT built from scratch
echo ==================================================
echo.
echo  Type a starting phrase and press Enter, and the
echo  model will continue it - one character at a time.
echo  (Just press Enter for a random start.)
echo.
set "userprompt="
set /p "userprompt=Your phrase: "
echo.
echo --------------------------------------------------
python sample.py --prompt "%userprompt%" --tokens 400 --temperature 0.7
echo.
echo --------------------------------------------------
echo.
set "again="
set /p "again=Generate another? (Y/N): "
if /i "%again%"=="Y" goto loop

echo.
echo  Bye!


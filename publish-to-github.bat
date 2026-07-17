@echo off
title tinygpt - Publish to GitHub
cd /d "%~dp0"

where git >nul 2>nul
if errorlevel 1 (
  echo.
  echo   Git is not installed. Get it from  https://git-scm.com/download/win
  echo   ^(accept the defaults^), then run this again.
  echo.
  pause
  exit /b
)

if not exist ".git" (
  echo.
  echo   This folder is not a git repository. Nothing to publish.
  echo.
  pause
  exit /b
)

cls
echo ==================================================
echo     Publish tinygpt to GitHub
echo ==================================================
echo.
echo   STEP 1 (do this first, in your browser):
echo     Go to  https://github.com/new
echo     Create a NEW, EMPTY repository
echo     - no README, no .gitignore, no license.
echo.
echo   Once you have done that, answer the questions below.
echo.

set "ghuser="
set /p "ghuser=Your GitHub username: "
if "%ghuser%"=="" ( echo No username entered. & pause & exit /b )

set "ghrepo=tinygpt"
set /p "ghrepo=Repository name [tinygpt]: "
if "%ghrepo%"=="" set "ghrepo=tinygpt"

set "url=https://github.com/%ghuser%/%ghrepo%.git"
echo.
echo   Will push this project to:
echo     %url%
echo.
set "go="
set /p "go=Proceed? (Y/N): "
if /i not "%go%"=="Y" ( echo Cancelled - nothing was changed. & pause & exit /b )

echo.
git remote remove origin >nul 2>nul
git remote add origin "%url%"
git branch -M main
echo   Pushing... a browser window may open for you to sign in to GitHub.
echo.
git push -u origin main
if errorlevel 1 (
  echo.
  echo   Push did not complete. Common fixes:
  echo    - The GitHub repo must exist and be EMPTY.
  echo    - Sign in when the browser / credential window appears.
  echo    - Double-check the username and repository name.
  echo   See PUBLISHING.md for more help.
) else (
  echo.
  echo ==================================================
  echo   Success! Your project is live at:
  echo     https://github.com/%ghuser%/%ghrepo%
  echo ==================================================
)
echo.
pause

@echo off
rem Double-click to start Policy Assistant. Installs everything first if needed.
setlocal
cd /d "%~dp0"
title Policy Assistant

".venv\Scripts\python.exe" -c "import pypdf, docx" >nul 2>nul
if errorlevel 1 (
    echo First run: installing. This can take a few minutes...
    call "%~dp0install.bat" --quiet
    if errorlevel 1 ( pause & exit /b 1 )
)

echo.
echo  Starting Policy Assistant at http://127.0.0.1:8502/ (or the next free port shown below)
echo  Your browser opens automatically. Close this window to stop the app.
echo.
".venv\Scripts\python.exe" -m clausewright.web --open
pause

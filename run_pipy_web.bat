@echo off
rem Opens the pipy web UI in your browser, working in this folder.
rem Pass a folder to work somewhere else:  run_pipy_web.bat D:\my\project
cd /d "%~dp0"
title pipy web

if not exist ".venv\Scripts\python.exe" (
    echo pipy virtual environment not found.
    echo Run:  python -m venv .venv  then  .venv\Scripts\python.exe -m pip install -e ".[all]"
    pause
    exit /b 1
)

set "PIPY_PY=%~dp0.venv\Scripts\python.exe"
if not "%~1"=="" cd /d "%~1"
"%PIPY_PY%" -m pipy --ui web
if errorlevel 1 pause

@echo off
rem Opens pipy in its own console window, working in this folder.
cd /d "%~dp0"
title pipy

if not exist ".venv\Scripts\python.exe" (
    echo pipy virtual environment not found.
    echo Run:  python -m venv .venv  then  .venv\Scripts\python.exe -m pip install -e ".[all]"
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m pipy %*
if errorlevel 1 pause

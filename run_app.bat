@echo off
setlocal
cd /d "%~dp0"
title Pink Bag Price Estimator

rem ---- 1. find Python (the "py" launcher is installed by the python.org installer) ----
set "PY="
py -3 --version >nul 2>nul && set "PY=py -3"
if not defined PY python --version >nul 2>nul && set "PY=python"
if not defined PY (
    echo Python was not found.
    echo Install Python 3.12 or newer from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH" in the installer. Then double-click this file again.
    goto :fail
)

rem ---- 2. check the Python version (3.12 or newer) ----
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)"
if errorlevel 1 (
    echo This app needs Python 3.12 or newer. Your version is:
    %PY% --version
    goto :fail
)

rem ---- 3. create the virtual environment (first run only) ----
if not exist ".venv\Scripts\python.exe" (
    echo Creating the virtual environment ^(first run only^)...
    %PY% -m venv .venv
    if errorlevel 1 goto :fail
)

rem ---- 4. install the libraries (quick when they are already installed) ----
echo Installing the libraries ^(the first run takes a few minutes^)...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :fail

rem ---- 5. start the app ----
echo.
echo Starting the app. Your browser opens by itself (http://localhost:8501).
echo To stop the app, close this window.
echo.
".venv\Scripts\python.exe" -m streamlit run app.py
goto :end

:fail
echo.
echo Something went wrong. Read the message above and the Troubleshooting part of README.md.

:end
echo.
pause

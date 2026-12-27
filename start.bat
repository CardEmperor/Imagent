@echo off
rem Installs the app on the first run, then starts it and opens it in the browser.
cd /d "%~dp0"
set "PY="
py -3 -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1 && set "PY=python"
if not defined PY goto nopython
if not exist ".venv\Scripts\python.exe" (
  echo Setting up. This takes a few minutes the first time.
  %PY% -m venv .venv || goto failed
)
".venv\Scripts\python.exe" -m pip install -qq --disable-pip-version-check -e . || goto failed
".venv\Scripts\python.exe" -m valuation_agent serve
if errorlevel 1 goto failed
exit /b 0

:nopython
echo Python 3.11 or later is needed. Install it from https://www.python.org/downloads/
echo Tick "Add python.exe to PATH" in the installer, then open this file again.
pause
exit /b 1

:failed
echo.
echo It did not start. The message above says why.
pause
exit /b 1

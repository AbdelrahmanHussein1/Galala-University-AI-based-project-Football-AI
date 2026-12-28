@echo off
rem AI Football Arena control room: starts the local server and opens the browser.
rem Needs the project's virtual environment (.venv). Close this window to stop the server.
setlocal
set "ROOT=%~dp0.."
set "PY=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Could not find %PY%
  echo Create the project virtual environment first, see the project README.
  pause
  exit /b 1
)
"%PY%" "%~dp0server.py" --open
if errorlevel 1 pause

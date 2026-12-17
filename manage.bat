@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONPATH="
set "PYTHONHOME="
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -I -X utf8 "%~dp0manage.py" %*
    goto done
)
py -3.13 -V >nul 2>&1
if not errorlevel 1 (
    py -3.13 -I -X utf8 "%~dp0manage.py" %*
    goto done
)
python -I -c "import sys; sys.exit(sys.version_info[:2] != (3,13))" >nul 2>&1
if errorlevel 1 (
    echo Python 3.13 is required. Install it from https://www.python.org/downloads/windows/
    exit /b 1
)
python -I -X utf8 "%~dp0manage.py" %*
:done
exit /b %errorlevel%

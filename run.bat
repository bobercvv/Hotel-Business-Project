@echo off
setlocal
call "%~dp0manage.bat" run %*
set "rc=%errorlevel%"
if not defined CI if "%~1"=="" if not "%rc%"=="0" pause
exit /b %rc%

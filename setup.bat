@echo off
setlocal
call "%~dp0manage.bat" setup %*
set "rc=%errorlevel%"
if not defined CI if "%~1"=="" pause
exit /b %rc%

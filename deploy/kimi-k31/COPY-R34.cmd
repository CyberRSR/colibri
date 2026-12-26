@echo off
setlocal
cd /d "%~dp0" || exit /b 1
python -B ".\tools\k34_copy.py" %*
exit /b %errorlevel%

@echo off
setlocal
cd /d "%~dp0" || exit /b 1
python -B ".\docs\experiments\kimi-k31-coding-r27\run.py" %*
set "result=%errorlevel%"
if not "%result%"=="0" echo Check the session summary.log and progress.log for details.
exit /b %result%

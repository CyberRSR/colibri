@echo off
setlocal
cd /d "%~dp0" || exit /b 1
python -B ".\tools\bench_kimi_k31_r30.py" %*
set "result=%errorlevel%"
if not "%result%"=="0" echo Check the session summary.log and progress.log in bench-r30-cpp.
exit /b %result%

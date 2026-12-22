@echo off
setlocal
cd /d "%~dp0" || exit /b 1
python -B ".\tools\bench_kimi_k31_r30_disks.py" %*
set "result=%errorlevel%"
if not "%result%"=="0" echo Check the error above. Results are in bench-r30-disks.
exit /b %result%

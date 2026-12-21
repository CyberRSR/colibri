@echo off
setlocal
cd /d "%~dp0" || exit /b 1
python -B ".\tools\bench_kimi_k31_r29.py" --ram-only %*
exit /b %errorlevel%

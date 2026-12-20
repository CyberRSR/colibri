@echo off
setlocal
cd /d "%~dp0" || exit /b 1
python -B ".\tools\bench_kimi_k31_r28_sessions.py" %*
exit /b %errorlevel%

@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not "%~1"=="" goto custom
python -B ".\tools\bench_kimi_k31_r37.py" ".\bench-r37\speed" --phase speed --repeat 2
if errorlevel 1 exit /b 1
python -B ".\tools\bench_kimi_k31_r37.py" ".\bench-r37\quality" --phase quality
exit /b %errorlevel%
:custom
python -B ".\tools\bench_kimi_k31_r37.py" %*
exit /b %errorlevel%

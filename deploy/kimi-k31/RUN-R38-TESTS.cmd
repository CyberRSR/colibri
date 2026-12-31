@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not "%~1"=="" goto custom
set "suite=.\tools\bench_kimi_k31_r38.py"
python -B -u "%suite%" ".\bench-r38\screen" --phase screen --profiles compact-fixed compact compact-bias compact-c3 compact-c4 compact-c5 compact-bias-c5 compact-c3-suffix compact-eco compact-stock
if errorlevel 1 exit /b 1
python -B -u "%suite%" ".\bench-r38\speed" --phase speed --profiles compact-c5 compact-bias-c5 --repeat 2
if errorlevel 1 exit /b 1
python -B -u "%suite%" ".\bench-r38\quality" --phase quality --profiles compact compact-c5 compact-bias-c5
if errorlevel 1 exit /b 1
python -B -u "%suite%" ".\bench-r38\holdout" --phase holdout --profiles compact compact-c5 compact-bias-c5
exit /b %errorlevel%
:custom
python -B -u ".\tools\bench_kimi_k31_r38.py" %*
exit /b %errorlevel%

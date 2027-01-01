@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "suite=.\tools\bench_kimi_k31_r40.py"
if not "%~1"=="" goto custom
for %%P in (smoke long speed quality holdout sizes) do (
    if "%%P"=="speed" (
        python -B -u "%suite%" ".\bench-r40\%%P" --phase %%P --repeat 4
    ) else if "%%P"=="long" (
        python -B -u "%suite%" ".\bench-r40\%%P" --phase %%P --repeat 4
    ) else if "%%P"=="sizes" (
        python -B -u "%suite%" ".\bench-r40\%%P" --phase %%P --profiles cpu-shared control-shared-cut640
    ) else (
        python -B -u "%suite%" ".\bench-r40\%%P" --phase %%P
    )
    if errorlevel 1 exit /b 1
)
exit /b 0
:custom
python -B -u "%suite%" %*
exit /b %errorlevel%

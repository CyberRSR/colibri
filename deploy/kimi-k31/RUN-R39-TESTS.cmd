@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "suite=.\tools\bench_kimi_k31_r39.py"
if not "%~1"=="" goto custom
set "profiles=control win32-seed-merge-plain-gpu1-ram186"
for %%P in (smoke long speed quality holdout) do (
    if "%%P"=="speed" (
        python -B -u "%suite%" ".\bench-r39\%%P" --phase %%P --profiles %profiles% --repeat 4
    ) else if "%%P"=="long" (
        python -B -u "%suite%" ".\bench-r39\%%P" --phase %%P --profiles %profiles% --repeat 2
    ) else (
        python -B -u "%suite%" ".\bench-r39\%%P" --phase %%P --profiles %profiles%
    )
    if errorlevel 1 exit /b 1
)
exit /b 0
:custom
python -B -u "%suite%" %*
exit /b %errorlevel%

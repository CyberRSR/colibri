@echo off
setlocal
cd /d "%~dp0" || exit /b 1
call ".\RUN-R29-TESTS.cmd" --output ".\bench-r29-memory" --profiles stock split16 rows32 rows64 rows128 rows256 fused128 lp16 lp32 lp64 lpAll %*
exit /b %errorlevel%

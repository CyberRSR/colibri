@echo off
setlocal
cd /d "%~dp0" || exit /b 1
call ".\RUN-R30-TESTS.cmd" --output ".\bench-r30-extra" --profiles stock fast equalEF swapEF swapRanges favorF readers depth three alignD cap16 whole whole16 %*
exit /b %errorlevel%

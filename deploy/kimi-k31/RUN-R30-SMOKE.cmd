@echo off
setlocal
call "%~dp0RUN-R30-TESTS.cmd" --smoke --check-logits --profiles stock hybrid32 %*
exit /b %errorlevel%

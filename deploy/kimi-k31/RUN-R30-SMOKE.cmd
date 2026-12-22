@echo off
setlocal
call "%~dp0RUN-R30-TESTS.cmd" --smoke --check-logits --profiles stock hybrid24 %*
exit /b %errorlevel%

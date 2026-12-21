@echo off
setlocal
call "%~dp0RUN-R29-TESTS.cmd" --smoke --check-logits --profiles stock fused128 pipe64lp %*
exit /b %errorlevel%

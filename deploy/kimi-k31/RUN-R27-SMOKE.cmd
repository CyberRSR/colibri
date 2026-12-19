@echo off
setlocal
call "%~dp0RUN-R27-TESTS.cmd" --smoke --check-logits %*
exit /b %errorlevel%

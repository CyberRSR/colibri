@echo off
setlocal
call "%~dp0RUN-R28-TESTS.cmd" --smoke --check-logits --profiles fixed lookup head %*
exit /b %errorlevel%

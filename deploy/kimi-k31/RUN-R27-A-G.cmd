@echo off
setlocal
call "%~dp0RUN-R27-TESTS.cmd" --profiles A G %*
exit /b %errorlevel%

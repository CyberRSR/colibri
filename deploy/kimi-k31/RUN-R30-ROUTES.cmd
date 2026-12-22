@echo off
setlocal
call "%~dp0RUN-R30-TESTS.cmd" --smoke --check-logits --profiles routeSplit routeWhole routeHybrid %*
exit /b %errorlevel%

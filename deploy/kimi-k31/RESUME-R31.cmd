@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "session="
for /f "delims=" %%S in ('dir /ad /b /o-n "bench-r31\*-speed" 2^>nul') do if not defined session set "session=%%S"
if not defined session (
  echo No speed session here. Use RUN-R31-TESTS.cmd to start one.
  exit /b 1
)
echo Resuming %session%
call ".\RUN-R31-TESTS.cmd" --resume "bench-r31\%session%" %*
exit /b %errorlevel%

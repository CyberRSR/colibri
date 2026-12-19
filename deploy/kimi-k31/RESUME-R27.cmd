@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "session="
for /f "delims=" %%S in ('dir /ad /b /o-n "docs\experiments\kimi-k31-coding-r27\bench-r27\*-speed" 2^>nul') do if not defined session set "session=%%S"
if not defined session (
  echo No speed session here. Use RUN-R27-TESTS.cmd to start one.
  exit /b 1
)
echo Resuming %session%
call ".\RUN-R27-TESTS.cmd" --resume "docs\experiments\kimi-k31-coding-r27\bench-r27\%session%" %*
exit /b %errorlevel%

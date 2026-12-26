@echo off
setlocal
cd /d "%~dp0" || exit /b 1
echo Kimi K3.1 r34 tile16 ^(I^). D: source, E: F: C: targets.
echo Only obsolete r34-tile16\hot.bin and hot.idx can be replaced.
echo All 188 original model shards per drive are required and will be kept.
python -B -u ".\tools\k34_sync.py" %*
set "result=%errorlevel%"
if not "%result%"=="0" echo Check the error above. Stop Kimi before syncing and retry.
exit /b %result%

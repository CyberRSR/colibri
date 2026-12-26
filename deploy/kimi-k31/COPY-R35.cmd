@echo off
setlocal
cd /d "%~dp0" || exit /b 1
echo Kimi K3.1 r35. Only missing r35-layers8 files on E: F: C: will be copied from D:.
python -B -u ".\tools\k35_tiles.py" --copy %*
exit /b %errorlevel%

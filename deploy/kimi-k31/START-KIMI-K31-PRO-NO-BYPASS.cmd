@echo off
rem Same r37 launch profile, with Windows BypassIO disabled for this process.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\start_kimi_k31_pro_4090.ps1" -TileBypass 0 %*
if errorlevel 1 exit /b 1

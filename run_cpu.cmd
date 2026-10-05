@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_cpu.ps1" %*
exit /b %errorlevel%

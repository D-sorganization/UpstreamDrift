@echo off
rem Turnkey Capture Rig launcher (#16847): doctor preflight first, GUI only if it passes.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch_capture_rig.ps1" %*
exit /b %ERRORLEVEL%

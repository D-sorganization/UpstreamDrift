@echo off
setlocal
cd /d "%~dp0"
if not exist SwingLab_Viewer.html (
  node build.mjs
  if errorlevel 1 goto failed
)
echo SwingLab is running locally. Close this window to stop.
python launch.py
if not errorlevel 1 exit /b 0
:failed
echo Unable to start SwingLab. Check Python 3.10+ and the extracted files.
pause
exit /b 1

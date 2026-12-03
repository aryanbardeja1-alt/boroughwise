@echo off
cd /d "%~dp0"
echo Downloading Fix London datasets into data\raw ...
if exist "%USERPROFILE%\anaconda3\python.exe" (
  "%USERPROFILE%\anaconda3\python.exe" scripts\fetch_raw.py
) else (
  py scripts\fetch_raw.py || python scripts\fetch_raw.py
)
echo.
pause

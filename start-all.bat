@echo off
rem start-all.bat - Launch backend and frontend dev servers (Windows)
echo Starting backend and frontend in new PowerShell windows...
powershell -NoExit -ExecutionPolicy Bypass -Command "& '%~dp0dev-start.ps1'"
exit /b 0

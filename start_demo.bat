@echo off
rem Double-click: starts the DR3 website and opens it. Close this window to stop it.
cd /d "%~dp0"
start "" /b cmd /c "curl -s -o nul --retry 90 --retry-delay 1 --retry-connrefused http://127.0.0.1:8000/ && start http://localhost:8000"
.venv\Scripts\python.exe -m uvicorn app:app
pause

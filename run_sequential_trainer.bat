@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>&1
if %errorlevel% neq 0 (
  echo Python not found in PATH. Please install Python or add it to PATH.
  pause
  exit /b 1
)
python "%~dp0sequential_trainer.py"
pause
endlocal
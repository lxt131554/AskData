@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not defined OLLAMA_MODELS if exist "G:\ollama\model\manifests\registry.ollama.ai\library\llama3\8b" set "OLLAMA_MODELS=G:\ollama\model"
set "PYEXE=python"
if exist "..\.venv\Scripts\python.exe" set "PYEXE=..\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PYEXE=.venv\Scripts\python.exe"
"%PYEXE%" -B start_local.py %*
set "rc=%errorlevel%"
if not "%rc%"=="0" if "%~1"=="" pause
exit /b %rc%

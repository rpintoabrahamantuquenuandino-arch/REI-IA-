@echo off
rem Inicia Rei en el escritorio usando el entorno local del proyecto.
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" -m ultron.ultron_desktop

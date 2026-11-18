@echo off
rem Moonshine speech-to-text server (CPU). Settings: .env next to this file.
cd /d "%~dp0"
".venv\Scripts\python.exe" server.py

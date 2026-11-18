@echo off
rem Audio gateway (STT + TTS, llama-swap style). Models: config.yaml. Key: .env
cd /d "%~dp0"
".venv\Scripts\python.exe" gateway.py

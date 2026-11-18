@echo off
rem Memorize: speech (1236, web UI at /ui), LLMs (1234) and embeddings (8100). Models: config.yaml, llm.yaml
cd /d "%~dp0"
".venv\Scripts\python.exe" server\main.py

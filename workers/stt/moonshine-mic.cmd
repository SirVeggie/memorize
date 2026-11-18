@echo off
rem Live microphone dictation with Moonshine (CPU). Ctrl+C to stop.
rem Model arch: 5 = medium streaming, 4 = small streaming (lighter on CPU).
set "ARCH=%~1"
if "%ARCH%"=="" set "ARCH=5"
"%~dp0moonshine\.venv\Scripts\python.exe" -m moonshine_voice.cli mic --language en --model-arch %ARCH%

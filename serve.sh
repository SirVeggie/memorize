#!/usr/bin/env bash
# Memorize on port 6366: /v1 (or /stt/v1, /tts/v1, /llm/v1, /embed/v1) and the web UI at /ui. Models: config.yaml, llm.yaml, local.yaml
cd "$(dirname "$0")"
exec .venv/bin/python server/main.py

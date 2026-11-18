#!/usr/bin/env bash
# Moonshine speech-to-text server (CPU). Settings: .env next to this file.
cd "$(dirname "$0")"
exec .venv/bin/python server.py

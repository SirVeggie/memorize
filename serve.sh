#!/usr/bin/env bash
# Memorize: speech (1236, web UI at /ui), LLMs (1234) and embeddings (8100). Models: config.yaml, llm.yaml
cd "$(dirname "$0")"
exec .venv/bin/python server/main.py

#!/bin/sh
# The server: models from ./models, settings from ./.env, database and recordings in ./data
cd "$(dirname "$0")"
MODELS_DIR="$PWD/models" DATA_DIR="$PWD/data" exec .venv/bin/python -m uvicorn heartapi.app:app --host 0.0.0.0 --port 8000

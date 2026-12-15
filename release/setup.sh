#!/bin/sh
# One-time setup: a Python environment in .venv with everything the server needs.
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/python -m pip install -e ml -e backend
echo "Done. Start the server with ./start-server.sh"

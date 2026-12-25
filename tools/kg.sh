#!/usr/bin/env bash
# The Kaggle CLI with the credentials from .env, never printed. CPU only: a kernel asking for a GPU or TPU is not pushed
# (the GPU quota of this account belongs to other work).
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export KAGGLE_USERNAME="$(grep '^KAGGLE_USERNAME=' "$ROOT/.env" | cut -d= -f2- | tr -d '\r')"
export KAGGLE_API_TOKEN="$(grep '^KAGGLE_API_TOKEN=' "$ROOT/.env" | cut -d= -f2- | tr -d '\r')"
export KAGGLE_KEY="unused-bearer-token-is-used"
export PYTHONUTF8=1
if [ "$1" = "kernels" ] && [ "$2" = "push" ]; then
  dir="."; prev=""
  for a in "$@"; do [ "$prev" = "-p" ] || [ "$prev" = "--path" ] && dir="$a"; prev="$a"; done
  meta="$dir/kernel-metadata.json"
  if [ ! -f "$meta" ] || ! grep -q '"enable_gpu": *false' "$meta" || ! grep -q '"enable_tpu": *false' "$meta"; then
    echo "refused: $meta must say \"enable_gpu\": false and \"enable_tpu\": false (CPU only)" >&2; exit 3
  fi
fi
exec "$ROOT/.venv/Scripts/kaggle.exe" "$@"

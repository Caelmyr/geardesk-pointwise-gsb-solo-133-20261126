#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONDONTWRITEBYTECODE=1
export GEARDESK_DATA="${GEARDESK_DATA:-$PWD/data}"
export GEARDESK_HOST="${GEARDESK_HOST:-127.0.0.1}"
export PORT="${PORT:-19937}"
exec "${GEARDESK_PYTHON:-python3}" app.py

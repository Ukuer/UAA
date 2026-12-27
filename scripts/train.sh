#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:-configs/uaa.py}"
NPROC="${NPROC:-4}"
shift || true
exec torchrun --standalone --nproc_per_node="${NPROC}" train.py --config "${CONFIG}" "$@"

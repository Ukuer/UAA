#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

CHECKPOINT="${1:?usage: scripts/evaluate.sh CHECKPOINT [extra evaluate.py options]}"
shift
exec python evaluate.py --config configs/uaa.py --checkpoint "${CHECKPOINT}" "$@"

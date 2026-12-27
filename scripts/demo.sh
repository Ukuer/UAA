#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE="${1:?usage: scripts/demo.sh IMAGE CHECKPOINT [output.png]}"
CHECKPOINT="${2:?usage: scripts/demo.sh IMAGE CHECKPOINT [output.png]}"
OUTPUT="${3:-outputs/augmentation_comparison.png}"
exec python demo.py --image "${IMAGE}" --checkpoint "${CHECKPOINT}" --output "${OUTPUT}"

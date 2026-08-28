#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
export BABYWATCHER_DATA="${BABYWATCHER_DATA:-$HOME/data/babywatcher}"
if [[ -d "${ROOT}/.venv" ]]; then source "${ROOT}/.venv/bin/activate"; fi
python - << 'PY'
from babywatcher.rtmpose_runner import train_or_skip
raise SystemExit(train_or_skip())
PY

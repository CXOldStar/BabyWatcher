#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d "${ROOT}/.venv" ]]; then source "${ROOT}/.venv/bin/activate"; fi
python - << 'PY'
from babywatcher.rtmpose_runner import has_mmpose, has_rtmlib, print_install_hint
if has_mmpose():
    print("请在 mmpose 仓库内运行 tools/test.py，见 configs/rtmpose/README.md")
elif has_rtmlib():
    print("仅有 rtmlib：改用 scripts/rtmpose/smoke_cpu.sh")
else:
    print_install_hint()
raise SystemExit(0)
PY

#!/usr/bin/env bash
# 创建 .venv 并安装 CPU 依赖。可选参数 gpu。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"
VENV="${ROOT}/.venv"
if [[ ! -d "$VENV" ]]; then
  "$PYTHON" -m venv "$VENV"
fi
source "$VENV/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "${ROOT}/requirements-cpu.txt"
if [[ -f "${ROOT}/pyproject.toml" ]]; then
  python -m pip install -e "${ROOT}"
fi
if [[ "${1:-}" == "gpu" ]]; then
  echo "gpu 模式：请先按 pytorch.org 安装 CUDA torch，再 pip install -r requirements-gpu.txt"
fi
echo "完成。source ${VENV}/bin/activate"
echo "export BABYWATCHER_DATA=\${BABYWATCHER_DATA:-\$HOME/data/babywatcher}"

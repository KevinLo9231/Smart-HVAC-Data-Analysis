#!/usr/bin/env bash
set -e
cd "$(pwd)"

# ⚠️ 強制使用 Linux 內新建的 venv
if [ -d ".venv" ]; then
  echo "⚠️ existing .venv detected (likely Windows-built), removing"
  rm -rf .venv
fi

python -m venv .venv
source .venv/bin/activate

python -m pip install -U pip
pip install -r requirements.txt

python -c "import xgboost; print('xgboost OK:', xgboost.__version__)"

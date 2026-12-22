#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
if [[ "$(uname -s)" == "Linux" ]]; then
  .venv/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/python -m pip install -r requirements-models.txt
if [[ ! -f .env ]]; then cp .env.example .env; fi
.venv/bin/python scripts/migrate_settings.py
.venv/bin/python scripts/download_models.py --all --llm
.venv/bin/python scripts/doctor.py
echo 'Setup finished. Run: bash start.sh'

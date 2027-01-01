#!/bin/bash
set -euo pipefail
WHISK_PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$WHISK_PROJECT_DIR"

# Dependencies are installed only when missing. Normal play works offline.
if [[ ! -x .venv/bin/python ]]; then
  WHISK_PYTHON=""
  for candidate in python3 python3.13 python3.12 python3.11 python3.10 python; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; sys.exit(not (sys.version_info[:2] >= (3, 10)))' >/dev/null 2>&1; then
      WHISK_PYTHON="$candidate"
      break
    fi
  done
  if [[ -z "$WHISK_PYTHON" ]]; then
    echo "Python 3.10 or later is needed. Install Python, then open this launcher again."
    read -r -p "Press Return to close. "
    exit 1
  fi
  "$WHISK_PYTHON" -m venv .venv
fi
if ! .venv/bin/python -c 'import fastapi, uvicorn' >/dev/null 2>&1; then
  echo "Installing the local game dependencies (internet is needed for this first setup)."
  .venv/bin/python -m pip install -r backend/requirements.txt
fi
# One-time macOS setup lets GitHub Pages mode buttons start this local copy.
if [[ "$(uname -s)" == "Darwin" ]]; then
  .venv/bin/python -B scripts/install_launcher.py
fi
if [[ $# -eq 0 ]]; then
  set -- --setup
fi
exec .venv/bin/python -B scripts/run_local.py "$@"

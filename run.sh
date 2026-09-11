#!/usr/bin/env bash
# CMN-MACE Studio launcher (Linux / macOS).
#   ./run.sh                 → activates the "mace" conda env and starts the app
#   ENV_NAME=other ./run.sh  → use another env name
set -euo pipefail
ENV_NAME="${ENV_NAME:-mace}"
cd "$(dirname "$0")"

if command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  if ! conda activate "$ENV_NAME"; then
    echo "Could not activate conda env '$ENV_NAME'. Create it with: conda env create -f environment.yml"
    exit 1
  fi
fi

exec python -m streamlit run app.py "$@"

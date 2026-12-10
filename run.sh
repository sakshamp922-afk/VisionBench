#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "Python 3.9+ is required."; exit 1; }
[ -d .venv ] || { echo "Creating a private Python environment in .venv ..."; python3 -m venv .venv; }
. .venv/bin/activate
python -m pip install --quiet --disable-pip-version-check -r requirements.txt
if [ ! -f .venv/.gpu_checked ]; then python -m visionbench setup; touch .venv/.gpu_checked; fi
exec python -m visionbench run "$@"

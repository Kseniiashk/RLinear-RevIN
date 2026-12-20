#!/usr/bin/env bash
# Export local results without overwriting tracked notebook cells.
set -eu
cd "$(dirname "$0")/.."
python report.py "$@"
python tracking.py
python -m jupyter nbconvert --to notebook --execute study.ipynb --output runs/study.ipynb --ExecutePreprocessor.timeout=240
python -m jupyter nbconvert --to html runs/study.ipynb --output study.html --no-input

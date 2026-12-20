#!/usr/bin/env bash
# Download only the private D3 archive. Keep the local Mac run set untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
cli="${KAGGLE_CLI:-kaggle}"
if [[ -x .work/kaggle-cli/bin/kaggle && -z "${KAGGLE_CLI:-}" ]]; then
    cli=.work/kaggle-cli/bin/kaggle
fi
ref="${KAGGLE_REF:-shumilovroman/ett-d3-revin-dec2026}"
mkdir -p .work
if [[ $# -eq 1 ]]; then
    archive="$1"
else
    status="$("$cli" kernels status "$ref")"
    printf '%s\n' "$status"
    if ! grep -Eiq '(^|[^a-z])complete(d)?([^a-z]|$)' <<<"$status"; then
        echo 'No finished version to download yet.'
        exit 1
    fi
    dir="$(mktemp -d .work/kaggle-download.XXXXXX)"
    "$cli" kernels output "$ref" -p "$dir" --file-pattern '^d3-export[.]zip$'
    archive="$dir/d3-export.zip"
fi
test -s "$archive"
python cloud.py --previous "$archive" --import-only --root runs/combined
export D3_REPORT_ROOT="$PWD/runs/combined"
python -m jupyter nbconvert --to notebook --execute study.ipynb --output runs/combined/study.ipynb --ExecutePreprocessor.timeout=240
python -m jupyter nbconvert --to html runs/combined/study.ipynb --output study.html --no-input
python report.py --root runs/combined --strict

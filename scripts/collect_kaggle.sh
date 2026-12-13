#!/usr/bin/env bash
# Download only the private D3 archive. Keep the local Mac run set untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
cli="${KAGGLE_CLI:-kaggle}"
if [[ -x .work/kaggle-cli/bin/kaggle && -z "${KAGGLE_CLI:-}" ]]; then
    cli=.work/kaggle-cli/bin/kaggle
fi
mkdir -p .work
if [[ $# -eq 1 ]]; then
    archive="$1"
elif [[ $# -eq 0 && -n "${KAGGLE_REF:-}" ]]; then
    ref="$KAGGLE_REF"
    status="$("$cli" kernels status "$ref")"
    printf '%s\n' "$status"
    if ! grep -Eiq '(^|[^a-z])complete(d)?([^a-z]|$)' <<<"$status"; then
        echo 'No finished version to download yet.'
        exit 1
    fi
    dir="$(mktemp -d .work/kaggle-download.XXXXXX)"
    "$cli" kernels output "$ref" -p "$dir" --file-pattern '^d3-export[.]zip$'
    archive="$dir/d3-export.zip"
else
    echo 'Pass a d3-export.zip path or set KAGGLE_REF=owner/slug for an authenticated CLI.' >&2
    exit 2
fi
if [[ ! -s "$archive" ]]; then
    echo "Missing or empty archive: $archive" >&2
    exit 1
fi
python cloud.py --previous "$archive" --import-only --root runs/combined
export D3_REPORT_ROOT="$PWD/runs/combined"
python -m jupyter nbconvert --to notebook --execute study.ipynb --output runs/combined/study.ipynb --ExecutePreprocessor.timeout=240
python -m jupyter nbconvert --to html runs/combined/study.ipynb --output study.html --no-input
python report.py --root runs/combined --strict

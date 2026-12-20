#!/usr/bin/env bash
# Run from a Python 3.11 environment. The two large ETTm1 jobs share the GPU in sequence.
set -eu
cd "$(dirname "$0")/.."
case "$*" in
    "") series=schools ;;
    --published-seeds) series=reproduction ;;
    *) echo "Usage: bash scripts/study.sh [--published-seeds]" >&2; exit 2 ;;
esac
export D3_REPORT_ROOT="$PWD/runs/$series"
mkdir -p "$D3_REPORT_ROOT"

python prepare.py
python -m pytest -q
device="${DEVICE:-$(python -c 'import torch; print("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")')}"
run_group() {
    local group=$1
    shift
    echo "$group started $(date)"
    local log="$D3_REPORT_ROOT/$group.log"
    if [ "$series" = reproduction ]; then set -- --published-seeds "$@"; fi
    python -u run.py --out "$D3_REPORT_ROOT" "$@" >>"$log" 2>&1 || {
        echo "See $log" >&2
        return 1
    }
    echo "$group finished $(date)"
}
if [ "$device" = mps ]; then
    run_group cpu --models RLinear RMLP DLinear &
    cpu=$!
    run_group patch --models PatchTST --match ETTh1 --device mps &
    patch=$!
    run_group times --models TimesNet --match ETTh1 --device mps &
    times=$!
    wait "$cpu" || echo "CPU group failed"
    wait "$patch" || echo "PatchTST group failed"
    wait "$times" || echo "TimesNet group failed"
    run_group minute-patch --models PatchTST --match ETTm1 --device mps || echo "Check PatchTST"
    run_group minute-times --models TimesNet --match ETTm1 --device mps || echo "Check TimesNet"
else
    run_group all --device "$device" || echo "Check training log"
fi
python report.py --strict
python tracking.py --experiment "ETT-D3-$series"
python -m jupyter nbconvert --to notebook --execute study.ipynb \
    --output-dir "$D3_REPORT_ROOT" --output study.ipynb --ExecutePreprocessor.timeout=240
python -m jupyter nbconvert --to html "$D3_REPORT_ROOT/study.ipynb" \
    --output-dir "$D3_REPORT_ROOT" --output study.html --no-input

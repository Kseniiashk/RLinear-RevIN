#!/usr/bin/env bash
# Follow the process(es) started by the project, then export once more and exit.
set -eu
cd "$(dirname "$0")/.."
if [ "$#" -eq 0 ]; then echo "Pass at least one worker PID" >&2; exit 2; fi
active() {
    for pid in "$@"; do
        if kill -0 "$pid" 2>/dev/null; then return 0; fi
    done
    return 1
}
last=0
rendered=0
while active "$@"; do
    count=$(find runs/full -name metrics.json | wc -l)
    if [ "$count" -gt "$last" ]; then
        python report.py && python tracking.py && last=$count
        now=$(date +%s)
        if [ $((now-rendered)) -ge 900 ]; then
            bash scripts/refresh.sh && rendered=$now
        fi
    fi
    sleep 120
done
bash scripts/refresh.sh
python report.py --strict

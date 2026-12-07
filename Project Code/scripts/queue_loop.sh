#!/usr/bin/env bash
# Phase 10 follow-on queue (added with step 10.x5).
#   QUEUE_PARALLEL=16 QUEUE_ORDER=5,11,12 QUEUE_MIN_FREE_GB=6 scripts/queue_loop.sh [PID]
# Waits for PID (the running job_queue.py) to exit, then repeats: regenerate jobs.csv
# (new jobs appear when their inputs exist: block 6 after the ratio runs, abl-mlp after the
# matched-MLP tuning) and run every runnable job, 5 in parallel. Stops when nothing is
# runnable, or when a pass makes no progress (the remaining jobs failed: see
# logs/queue_failures.csv).
set -u
PAR=${QUEUE_PARALLEL:-5}
ORD=${QUEUE_ORDER:-}
MINFREE=${QUEUE_MIN_FREE_GB:-0}
ORDARG=()
[ -n "$ORD" ] && ORDARG=(--order "$ORD")
cd "$(dirname "$0")/.."
if [ -n "${1:-}" ]; then
  while kill -0 "$1" 2>/dev/null; do sleep 60; done
fi
prev=-1
while true; do
  .venv/bin/python scripts/make_jobs.py
  n=$(.venv/bin/python scripts/job_queue.py jobs.csv --dry-run | head -1 | cut -d' ' -f1)
  echo "$(date '+%F %T') runnable: $n"
  if [ "$n" -eq 0 ] || [ "$n" -eq "$prev" ]; then
    break
  fi
  prev=$n
  .venv/bin/python scripts/job_queue.py jobs.csv --parallel "$PAR" --min-free-gb "$MINFREE" "${ORDARG[@]}"
done
echo "$(date '+%F %T') queue_loop finished"

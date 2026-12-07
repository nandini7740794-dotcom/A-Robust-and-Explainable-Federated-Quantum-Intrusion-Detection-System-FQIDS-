#!/usr/bin/env bash
# Follow-on to the 2026-12-04 queue: Table 15 noise sweep once main seeds 0–4 exist, then the error-bar inputs.
#   scripts/followon_noise.sh     (run in tmux; waits, then 2 sweeps at a time)
set -u
cd "$(dirname "$0")/.."
need() { for ds in unsw cicids; do for s in 0 1 2 3 4; do ls runs/main_${ds}_${s}_*/metrics.json >/dev/null 2>&1 || return 1; done; done; }
until need; do sleep 300; done
echo "$(date '+%F %T') main seeds 0–4 finished; noise sweep starts"
mkdir -p results/noise_pre_protocol && mv results/noise/*.csv results/noise_pre_protocol/ 2>/dev/null
for s in 0 1 2 3 4; do
  OMP_NUM_THREADS=4 .venv/bin/python scripts/noise_eval.py --dataset unsw --seed $s > logs/noise_unsw_$s.log 2>&1 &
  OMP_NUM_THREADS=4 .venv/bin/python scripts/noise_eval.py --dataset cicids --seed $s > logs/noise_cicids_$s.log 2>&1
  wait
done
.venv/bin/python scripts/noise_eval.py --merge
.venv/bin/python scripts/errorbar_inputs.py
echo "$(date '+%F %T') followon_noise finished (errorbars under results/ are local-only, gitignored)"

#!/usr/bin/env bash
# Benchmarks for I11 step 0.6: one copy alone ("single"), then 5 copies at once
# ("parallel"), each with OMP_NUM_THREADS=4. Per-copy CSVs go to logs/bench/;
# the summary (single and parallel samples/s per measurement) goes to results/bench.csv.
# Run from the project root: bash scripts/bench_parallel.sh
set -euo pipefail

PY=.venv/bin/python
N_PAR=5
RAW=logs/bench
export OMP_NUM_THREADS=4
mkdir -p "$RAW" results

echo "single copy..."
$PY scripts/bench_qnn.py --out "$RAW/single_0.csv" --mode single --copy 0

echo "$N_PAR parallel copies..."
pids=()
for i in $(seq 0 $((N_PAR - 1))); do
  $PY scripts/bench_qnn.py --out "$RAW/parallel_$i.csv" --mode parallel --copy "$i" \
    > "$RAW/parallel_$i.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

$PY - "$RAW" <<'EOF'
"""Merge per-copy CSVs into results/bench.csv (single rate, parallel per-copy mean and total)."""
import glob, sys
import pandas as pd

raw = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(f"{sys.argv[1]}/*.csv")))
key = ["measurement", "device", "batch"]
single = raw[raw["mode"] == "single"].set_index(key)["samples_per_s"].rename("single_samples_per_s")
par = raw[raw["mode"] == "parallel"].groupby(key)["samples_per_s"]
out = pd.concat([single,
                 par.mean().rename("parallel_per_copy_samples_per_s"),
                 par.sum().rename("parallel_total_samples_per_s"),
                 par.count().rename("parallel_copies")], axis=1).reset_index()
out["omp_num_threads"] = 4
out.to_csv("results/bench.csv", index=False, float_format="%.1f")
print(out.to_string(index=False))
EOF

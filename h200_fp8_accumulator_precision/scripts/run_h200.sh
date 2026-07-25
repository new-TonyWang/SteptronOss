#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT/results" "$ROOT/logs"
python "$ROOT/scripts/fp8_accum_repro.py" --out "$ROOT/results/h200_fp8_results.jsonl" \
  2>&1 | tee "$ROOT/logs/h200_run.log"
python "$ROOT/scripts/summarize.py" "$ROOT/results/h200_fp8_results.jsonl" \
  | tee "$ROOT/results/summary.csv"


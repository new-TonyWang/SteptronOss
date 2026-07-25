#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CUTLASS_ROOT=${CUTLASS_ROOT:-/inspire/hdd/project/qianghuaxuexi/public/kernel_pilot_public/cutlass}
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
mkdir -p "$ROOT/results" "$ROOT/logs"
COMMON=(-std=c++17 -O3 -arch=sm_90a -I"$CUTLASS_ROOT/include" -I"$CUTLASS_ROOT/tools/util/include")
"$NVCC" "${COMMON[@]}" "$ROOT/wgmma/wgmma_zero_add_probe.cu" -o "$ROOT/wgmma/wgmma_zero_add_probe"
"$NVCC" "${COMMON[@]}" -ptx "$ROOT/wgmma/wgmma_zero_add_probe.cu" -o "$ROOT/results/wgmma_zero_add_probe.ptx"
"$ROOT/wgmma/wgmma_zero_add_probe" 2>&1 | tee "$ROOT/results/wgmma_zero_add_results.csv" \
  | tee "$ROOT/logs/wgmma_zero_add_run.log"


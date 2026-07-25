#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CUTLASS_ROOT=${CUTLASS_ROOT:-/inspire/hdd/project/qianghuaxuexi/public/kernel_pilot_public/cutlass}
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
export PATH="$(dirname "$NVCC"):$PATH"
mkdir -p "$ROOT/results" "$ROOT/logs"
"$NVCC" -std=c++17 -O3 -arch=sm_90a \
  -I"$CUTLASS_ROOT/include" -I"$CUTLASS_ROOT/tools/util/include" \
  "$ROOT/wgmma/wgmma_fp8_accum.cu" -o "$ROOT/wgmma/wgmma_fp8_accum"
"$NVCC" -std=c++17 -O3 -arch=sm_90a -ptx \
  -I"$CUTLASS_ROOT/include" -I"$CUTLASS_ROOT/tools/util/include" \
  "$ROOT/wgmma/wgmma_fp8_accum.cu" -o "$ROOT/results/wgmma_fp8_accum.ptx"
if command -v nvdisasm >/dev/null 2>&1; then
  cuobjdump --dump-sass "$ROOT/wgmma/wgmma_fp8_accum" > "$ROOT/results/wgmma_fp8_accum.sass"
fi
"$ROOT/wgmma/wgmma_fp8_accum" | tee "$ROOT/results/wgmma_direct_results.csv" \
  2>&1 | tee "$ROOT/logs/wgmma_direct_run.log"

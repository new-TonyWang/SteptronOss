# H200 FP8 accumulator precision reproduction

This directory contains a direct H200 WGMMA FP8 accumulator probe and report.

Run on the configured H200 worker:

```bash
bash wgmma/build_and_run.sh
```

The primary evidence is `wgmma/wgmma_fp8_accum.cu`, generated PTX, and
`results/wgmma_direct_results.csv`. The older `scripts/` path is retained only
as a high-level torch/cuBLASLt comparison and is not used to infer hardware
accumulator precision.

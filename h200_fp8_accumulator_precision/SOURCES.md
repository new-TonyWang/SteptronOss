# Sources

- NVIDIA PTX ISA, WGMMA matrix fragments and `wgmma.mma_async` instruction definition.
  https://docs.nvidia.com/cuda/parallel-thread-execution/contents.html
- NVIDIA Tile IR numerical stability: native Hopper FP8 accumulation has
  intermediate precision wider than F16 but narrower than F32; periodic
  promotion is slower and more accurate.
  https://docs.nvidia.com/cuda/tile-ir/latest/sections/stability.html
- NVIDIA cuTile `mma`: `use_fast_acc` trades accumulator precision for throughput and affects Hopper FP8 inputs.
  https://docs.nvidia.com/cuda/cutile-python/generated/cuda.tile.mma.html
- NVIDIA cuBLAS documentation: `CUBLASLT_MATMUL_DESC_FAST_ACCUM` controls FP8 fast accumulation; disabling it periodically promotes intermediates to higher precision.
  https://docs.nvidia.com/cuda/cublas/index.html
- PyTorch issue #147971: describes Hopper Tensor Core FP8 fast accumulation in internal ~FP22 accumulators versus promotion to FP32 every 128 K elements.
  https://github.com/pytorch/pytorch/issues/147971
- PyTorch technical blog: analysis of reduced-precision matrix-multiply engines and mitigation through accumulator promotion.
  https://pytorch.org/blog/some-matrix-multiplication-engines-are-not-as-accurate-as-we-thought/
- PyTorch forum explanation mapping `use_fast_accum` to the cuBLASLt flag.
  https://discuss.pytorch.org/t/what-does-the-use-fast-accum-option-do-in-torch-scaled-mm/208719/2

# Transformer Engine MoE-expert fusion on H200 (Hopper / sm90)

**Question (from the TE-acceleration work):** can we speed up the MoE experts by using
Transformer Engine's *fused* grouped GEMM + SwiGLU operator, wiring the experts as
`te.ops.Sequential(GroupedLinear, ScaledSwiGLU, GroupedLinear)` so the TE fuser matches the
grouped-MLP pattern?

**Answer: no — not on H200.** TE's fused grouped-MLP kernel is gated to **Blackwell (sm100) +
MXFP8**. On Hopper (sm90) it is unavailable, the `te.ops.Sequential` falls back to three
separate ops, and TE never beats a native BF16 grouped-GEMM MLP (it matches it at best). The
earlier "TE is 13–22 % slower than native" result was **not a wiring mistake** — there is
simply no fused BF16 GEMM+SwiGLU path for the experts on this hardware.

Everything below was verified **on an actual H200** with a from-source build of Transformer
Engine **2.16.0** (the training env normally runs TE 2.11).

---

## 1. Why it can't fuse on H200

The only fused grouped-MLP op in TE 2.16 is
`transformer_engine/pytorch/ops/fused/forward_grouped_mlp.py::ForwardGroupedMLP_CuTeGEMMSwiGLU_MXFP8`.
Its gate:

```python
@classmethod
def is_supported(cls) -> bool:
    if int(os.environ.get("NVTE_CUTEDSL_FUSED_GROUPED_MLP", "0")) <= 0:
        return False
    if get_device_compute_capability()[0] != 10:   # 10 == Blackwell/sm100; H200 is (9, 0)
        return False
    if not _cudnn_frontend_version_supported():
        return False
    return True
```

It also uses `grouped_gemm_glu_wrapper_sm100` (an sm100-only cuDNN path) and an `MXFP8Quantizer`
— i.e. it is an **MXFP8**, **Blackwell-only** kernel, not a BF16 one.

The dense-path activation fusion doesn't help either:
`transformer_engine/pytorch/ops/fused/forward_linear_bias_activation.py::ForwardLinearBiasActivation`
explicitly does `raise NotImplementedError("Activations are not yet supported")` — only
`Linear + bias` fuses, never the SwiGLU/GELU epilogue. And `general_grouped_gemm(gelu=True)`
runs on Hopper but is **GELU only**, so it does not preserve Step3.5's SwiGLU semantics.

## 2. On-device confirmation (H200, TE 2.16, `NVTE_CUTEDSL_FUSED_GROUPED_MLP=1` forced on)

```
device: NVIDIA H200   compute_capability: (9, 0)
ForwardGroupedMLP_CuTeGEMMSwiGLU_MXFP8.is_supported() = False     # even with the flag forced on
```

`is_supported()` is False *even with the opt-in env flag on*, which proves the blocker is the
**compute-capability gate** (sm90 ≠ sm100), not a missing flag.

## 3. The `te.ops.Sequential` falls back to 3 unfused ops

Building `te.ops.Sequential(GroupedLinear, ScaledSwiGLU, GroupedLinear)` and inspecting the
realized `OperationFuser._forward_ops` on H200:

```
te.ops.Sequential fusion plan: ['GroupedLinear', 'ScaledSwiGLU', 'GroupedLinear'] => UNFUSED (fallback)
```

Three separate ops. The fuser does **not** collapse them into `ForwardGroupedMLP` because
`is_supported()` is False. (On Blackwell the same code would report a single fused op.)

## 4. Benchmark: TE never beats native on H200

`te.ops.Sequential` (unfused) vs a native grouped-GEMM MLP (`torch._grouped_mm` + SwiGLU),
fwd+bwd, BF16, H200. The two paths are numerically equivalent (max rel. diff ≈ 5e-3, bf16
level):

| shape (hidden × moe_hidden, experts, tokens) | native | TE ops.Sequential | TE vs native |
|---|---:|---:|---:|
| 1024 × 2048, 8 experts, 4096 tok | 0.70 ms | 2.00 ms | **+185 %** |
| 4096 × 4096, 8 experts, 8192 tok | 5.35 ms | 5.48 ms | **+2.5 %** |

At small shapes TE loses badly to the op-framework overhead; at compute-bound shapes it merely
*matches* native (both call cublas grouped GEMM) — there is no fusion to win with. This is
consistent with the earlier full Step3.5 A/B run (module-API TE, also unfused):

| Step3.5 100-step, single step (median) | native | TE | TE vs native |
|---|---:|---:|---:|
| Dense (hidden=256) | 7.83 ms | 9.53 ms | +21.7 % |
| Sparse MoE, EP=2 | 18.56 ms | 21.06 ms | +13.4 % |

Loss curves matched (dense identical; sparse final abs diff 3.5e-5, both converge to ~1.3e-3),
confirming TE is numerically fine — just not faster in BF16 on Hopper.

## 5. What *is* a viable TE lever on H200

The real Hopper speedup path is **FP8**, not BF16 activation fusion: run the expert (and dense
TP) GEMMs in FP8 via `te.Linear` / `te.GroupedLinear` with an FP8 recipe (e.g. `DelayedScaling`).
That works on the currently-installed TE 2.11 and does not need the fused grouped-MLP op. The
BF16 fused grouped-SwiGLU path only pays off once the model runs on **Blackwell (sm100)**, where
`use_te_grouped_mlp_fused` (below) will light up automatically.

## 6. Code

- `steptronoss/exp/base_exp.py` — new `MegatronTPConfig.use_te_grouped_mlp_fused` flag (opt-in,
  default off).
- `steptronoss/model/common/moe_block.py` — `GroupedExperts` gains
  `_build_te_grouped_mlp_ops()` / `_forward_te_fused()` building
  `te.ops.Sequential(GroupedLinear, ScaledSwiGLU, GroupedLinear)`; ETP reduction and the routing
  weight (via `moe_weighted_gather`, equivalent to folding it into `ScaledSwiGLU` since fc2 is
  linear/bias-free) stay in SteptronOSS. Packed `w1/w2` checkpoint contract is preserved. On
  Hopper this runs correctly but unfused; on Blackwell it enables the fused kernel.
- `tools/benchmark_te_grouped_mlp_fused.py` — the reproducible probe/benchmark used for this
  report (is_supported, fusion plan, numerical check, native-vs-TE timing).

## 7. Reproduce

Needs `transformer_engine >= 2.14` (ops API + the fused grouped-MLP op) and `torch >= 2.8`
(`torch._grouped_mm`). Run on H200 via the `h200-infra` skill:

```bash
python tools/benchmark_te_grouped_mlp_fused.py
```

Environment notes for the H200 infra (as of 2026-07-23):
- The training env `metis_cuda12.9` ships a metis-patched **TE 2.11**; TE 2.16 was staged as an
  isolated shadow (prebuilt `transformer_engine_cu12` manylinux_2_28 wheel + the PyTorch
  extension built from source on H200) and injected via `PYTHONPATH`, so the shared env was left
  untouched.
- The TE 2.16 PyTorch extension has **no prebuilt wheel** (sdist only). It is a plain
  `torch.utils.cpp_extension.CppExtension` (no CMake, no `.cu`), so it builds on H200 with g++
  (glibc 2.35, matching the runtime) in ~1 min — build it on H200, not on qz_dev (glibc 2.39).
- The H200 node's system CUDA is now **13.0** (`/usr/local/cuda-13.0`); the documented
  `/usr/local/cuda-12.9` is gone. The env/torch remain cu12 and use torch's bundled runtime, so
  this doesn't affect the CppExtension build.

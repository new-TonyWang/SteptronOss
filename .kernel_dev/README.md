# Fused MoE-expert SwiGLU GEMM — CuTe DSL (Hopper / sm90)

Custom **trainable** fused grouped-GEMM + SwiGLU kernel for the SteptronOSS MoE experts,
written in **CuTe DSL** (nvidia-cutlass-dsl 4.6.1). Motivation: TE/FlashInfer/vLLM's fused
grouped-MLP is Blackwell-MXFP8-only (inference-forward-only); we need a Hopper BF16 kernel
with a backward pass. See `tools/TE_H200_FUSION_REPORT.md`.

## Status

| Milestone | State |
|---|---|
| Baseline CuTe DSL grouped GEMM on H200 | ✅ validated (0.070 ms, 214 TFLOPS fp16, 4 groups) |
| **fc1 + SwiGLU fused (dense, dual-accumulator)** — `src/swiglu_gemm.py` | ✅ **validated** (fp16 2.5e-4, bf16 2.4e-3) |
| **Fused SwiGLU-backward (element-wise) CuTe kernel** — `src/swiglu_bwd.py` | ✅ **validated** (bf16 dgate 2.4e-3, dup 2.7e-3 vs torch autograd) |
| **End-to-end backward** (`autograd.Function`) — `src/fused_swiglu_autograd.py` | ✅ **validated** (bf16 dX 6.1e-3, dW1 5.8e-3 vs torch autograd) |
| **ncu profile + tune (forward)** — `profile/fwd_gemm/REPORT.md` | ✅ **done**: found register spill (dual [128,128] fp32 acc = 255 reg → spill); tile→(128,64) = **7.5×**; now **2.28× > native** at memory-bound M=512, 0.87–0.95× at compute-bound |
| **Grouped (variable-M) fc1+SwiGLU** — `src/swiglu_grouped_gemm.py` | ✅ **validated on H200**: tensormap-scheduler port with **6 tensormaps** (A/B/C/**B2**/**GATE**/**UP**), per-group SMEM descriptor updates, dual accumulator + SwiGLU epilogue, **emit_h** (gate/up stored via their own TMA tensormaps → no backward recompute), dual-acc warp-group heuristic. Variable-M 4096/2048/1024/1024 × 2048 × 4096 bf16 all PASS ≈ **738 TFLOP/s** (dual-GEMM count), zero padding. Wrapper: `fused_swiglu_grouped_autograd.py` — **zero weight copies** (B/B2 tensormaps point into packed `w1[e,:N]`/`w1[e,N:]`), persistent metadata buffers, compile cached by exact cluster count (tile-count buckets — no per-step recompile), backward = CuTe SwiGLU-bwd + per-expert mm. **e2e unbalanced (4:2:1:1): 0.90× → 1.17× native, PASS.** |
| fc2 grouped GEMM chain | ⏳ |
| Swap dgrad/wgrad scaffold matmuls for CuTe grouped GEMMs | ⏳ (folds into grouped port) |

## Full Step3.5 training benchmark (`tools/benchmark_cute_training_step3p5.py`)

Same harness/contract as the TE benchmark (identical init weights, fixed dataset, AdamW,
full `zero_grad→fwd→CE→bwd→clip→step` timing). Only delta: `use_cute_fused_swiglu=True`
routes `GroupedExperts` through the variable-M grouped CuTe kernel. H200, bf16, EP=1.

**Convergence (codex-parity: lr=5e-4, 100 steps, sparse 2L/hidden256/moe128):**
loss curves match pointwise at every eval step; final 0.001317 (native) vs 0.001286 (cute),
**abs diff 3.0e-5** — same magnitude as the TE run codex validated (3.5e-5). (At lr=2e-3 both
backends bounce chaotically near zero loss — not a correctness signal.)

**Step time (median, full training step):**

| config | native ms | cute ms | speedup | why |
|---|---:|---:|---:|---|
| small (hidden 256, seq 32) | 13.70 | 14.26 | 0.96× | expert work ~64 rows/layer; wrapper overhead (~0.3 ms/layer: hist sync + metadata H2D) dominates |
| seq-heavy (hidden 1024, moe 2048, seq 4096) | 16.59 | 16.50 | 1.01× | attention O(seq²) + vocab proj dominate the step (Amdahl) |
| expert-heavy (hidden 2048, moe 4096, seq 2048) | 19.24 | 18.30 | **1.05×** | expert MLP a real share of the step |

Reading: the isolated expert-MLP win (1.17–1.31×) survives integration but is diluted by the
non-expert portion of the step; whole-model gain scales with the experts' share of step time
(real Step3.5-10B has a much larger expert share than this reduced model).

**Wrapper overhead pass (done):** pinned staging ring (8 slots) for dims/ptrs + async H2D,
strides filled once per (E,N,K), per-expert pointers via integer arithmetic, and an
emit_h=False compiled variant for no-grad (eval) forwards. Small-config ratio 0.96×→0.99×;
correctness gate (e2e unbalanced 1.17×) unchanged.

**fc2 into the CuTe machinery (op-level fusion, done):** the kernel gained a plain mode
(`fused_swiglu=False`: single accumulator, B2 path compiled out, sB2 smem = 0) and fc2
(`y = a@W2ᵀ`) runs as a second tensormap launch of the SAME kernel — identical operand
layout class (A k-major, B [n,k] k-major), zero new layout variants.
`FusedExpertMLPGrouped` = fc1+SwiGLU → fc2 in one autograd node; the repo `grouped_gemm`
(per-expert python loop + torch.cat) is gone from the cute path fwd AND bwd.
Note: training must keep `a` for `dW2 = dYᵀ@a`, so a's HBM round-trip is fundamental —
even TE's Blackwell kernel fuses only fc1+SwiGLU. Results:
- e2e unbalanced: 1.17× → **1.29×** (all grads PASS incl. dw2 5.9e-3)
- training expert-heavy: 1.04× → **1.13×**; small: 0.99× → 1.01×; convergence diff 3.0e-5 unchanged

**EP=2 (2× H200, torchrun, done):** correctness holds — small-config loss curves matched,
final diff 2.6e-5 (same magnitude as EP=1); expert-heavy curves track. Speed ≈ parity
(0.98× / 0.99×): with EP=2 each rank keeps only half the expert FLOPs while EP all-to-all
adds fixed comm time, so the expert share of the step shrinks further (structural Amdahl,
not a kernel regression — per-rank kernel behavior is identical to EP=1).

## E2E model integration (`src/e2e_moe_test.py`)

Wires the kernel into the **repo's real MoE expert path**: imports
`steptronoss.model.utils.moe_utils` and compares against `routed_grouped_ffn` (native),
replacing only fc1+SwiGLU with the fused CuTe kernel (per-expert loop; fc2 + scatter/gather
stay native). Full fwd+bwd through `FusedSwiGLUMLP`.

**Update (优化后): e2e = 1.28× native** (same config, correctness unchanged PASS):

| step | fwd+bwd speedup | change |
|---|---:|---|
| baseline integration | 0.96× | per-expert loop + backward recompute |
| + emit gate/up from epilogue | 1.01× | backward recompute killed (kernel writes gate/up via extra TMA-store passes in the epi ring; `emit_h=True`, M padded to tile) |
| + batched experts (L dim, one launch) | 1.20× | `FusedSwiGLUMLPBatched`: balanced routing runs ALL experts in one kernel launch (grid z = expert); bmm scaffold backward |
| + batched fc2 (bmm) | **1.28×** | fwd 1.03×, bwd 1.48× |

**Variable-M grouped (unbalanced routing) — implemented** via `fused_swiglu_grouped`:
padded/masked grouped strategy (DeepGEMM masked-layout style) — each group padded to a
tile-aligned shared m_max, ONE batched launch, exact semantics (padded rows produce zero
outputs/gradients; autograd flows through pad/stack/slice). Verified e2e with histogram
[4096, 2048, 1024, 1024]: out 8.8e-3 / dx 6.8e-3 / dw1 3.6e-3 / dw2 5.9e-3 PASS.
Perf under 4:1 skew is 0.90x (padding waste ~2x on fc1) — heavy-skew perf needs the true
tensormap-scheduler port (grouped_gemm.py), which remains the follow-up along with
in-kernel fc2 fusion and CuTe grouped GEMMs for the dgrad/wgrad scaffolds.

**Correctness vs repo native — PASS** (tokens=4096, hidden=4096, Hff=2048, E=4, top-k=2, bf16):

| tensor | max_rel |
|---|---|
| out | 8.4e-3 |
| dx | 9.3e-3 |
| dw1 | 6.2e-3 |
| dw2 | 4.3e-3 |

**Speed — 0.96× (still slightly behind native e2e):**

| | native | cute | ratio |
|---|---:|---:|---:|
| fwd+bwd | 6.14 ms | 6.40 ms | 0.96× |
| fwd only | 2.19 | 2.29 | 0.96× |
| bwd (est) | 3.95 | 4.11 | 0.96× |

**Why**, despite the kernel being 1.13× standalone:
1. **Backward recomputes the activation** (`h = x@w1ᵀ`, a full extra fc1 GEMM ≈ 0.39 ms here)
   because the fused kernel emits only `out`, not `gate`/`up`. This is the dominant cost.
2. The fc1+SwiGLU speedup is **diluted** — scatter/gather and fc2 are identical in both paths.
3. **Per-expert loop**: 4 separate launches + per-call dlpack wrapping (needs the grouped port).

**Fix (ranked):** (a) emit `gate`/`up` from the kernel epilogue (they're already in registers)
to kill the recompute → projected ~1.03×; (b) grouped (variable-M) port to remove the
per-expert loop; (c) fuse fc2. Note (a) costs no extra HBM vs native, which materializes
`h` anyway.

## Performance (bf16, H200, tile **(128,128) + 2 warp groups** — fused vs native two-GEMM+SwiGLU)

Long sequence (Hff=2048, hid=4096):

| seq (tok) | fused µs | native µs | speedup | TFLOP/s | % bf16 peak |
|---:|---:|---:|---:|---:|---:|
| 20 480 | 860.8 | 975.9 | **1.13×** | 798 | 80.7 % |
| 40 960 | 1741.3 | 1956.5 | **1.12×** | 789 | 79.8 % |
| 61 440 | 2650.8 | 2933.9 | **1.11×** | 778 | 78.6 % |

Plus **2.28×** at memory-bound small-M (512 tok), where the fusion eliminates the
`[M, 2·Hff]` intermediate HBM round-trip.

**Optimization history:** 84.7 → 799 TFLOP/s (**9.4×**), 0.13× → 1.13× vs native.
Two fixes, both register-pressure related (the fusion carries *two* fp32 accumulators, so
per-thread accumulator cost is `2*M*N/(128*warp_groups)` — double the upstream kernel):
1. tile (128,128)→(128,64) removed the 255-reg spill (**7.5×**);
2. then a dual-accumulator-aware warp-group heuristic let `(128,128)` run on **2 warp
   groups** (128 regs, 2× tile area, MMA overlap) → **799 TFLOP/s**, beating cuBLAS.

Cluster/TMA-multicast was measured and **hurts** (tensor-bound, not A-traffic-bound).
See `profile/fwd_gemm/REPORT.md` for the ncu evidence.

### Backward decomposition

`out = silu(gate)*up`, `gate|up = X @ w1^T` (w1 = packed `[Wg;Wu]` = `[2*Hff, hidden]`):
- `dgate,dup = SwiGLU_bwd(dOut, gate, up)` — **CuTe** fused element-wise (`silu`, `silu'`, products in one pass).
- `dX = [dgate|dup] @ w1`  (dgrad, contraction 2*Hff)
- `dW1 = [dgate|dup]^T @ X` (K-grouped wgrad, contraction M)

The two GEMMs are plain (currently torch matmul SCAFFOLD; swap to the CuTe grouped GEMM).

## Design

SwiGLU (`silu(gate)*up`) combines two output columns `Hff` apart — a plain per-element
epilogue can't reach both. Solution: **dual accumulator**. `W_gate` and `W_up` are each
`[hidden, Hff]`; the mainloop shares the `X` tile and runs **two WGMMAs** into two
accumulators `acc_gate`, `acc_up` (identical tiling). The epilogue then does a trivial
element-wise `silu(acc_gate)*acc_up` → output `[M, Hff]`. No cross-column access, no
interleaved-weight permutation.

`src/swiglu_gemm.py` is derived from CUTLASS `examples/python/CuTeDSL/cute/hopper/kernel/
dense_gemm/dense_gemm.py` (tag v4.6.1, BSD-3). Changes: second B operand (`W_up`) threaded
through TMA/smem/pipeline (`sB2`, `tma_atom_b2`, `+`tx bytes, `_compute_stages` counts 2×B),
second WGMMA into `accumulators_up`, and the SwiGLU epilogue
(`silu = gate * rcp(1+exp(-gate))`, via `cutlass.cute.math`). bf16 enabled in
`is_valid_dtypes`.

## Validation (H200, sm90)

```
fp16  M=512  N=1024 K=256   max_rel = 2.50e-4   PASS
bf16  M=512  N=1024 K=512   max_rel = 2.38e-3   PASS
bf16  M=1024 N=2048 K=1024  max_rel = 2.55e-3   PASS
```
(vs torch `silu(X@Wg)*(X@Wu)`; errors are at dtype precision.)
Native torch two-GEMM+SwiGLU forward baseline (bf16, 1024×2048×1024): 0.029 ms.

## Run (H200 via h200-infra skill)

Env `kernel_dev` (CuTe DSL 4.6.1, torch 2.13+cu130, CUDA 13.0). Shared work dir:
`qz_dev:/inspire/hdd/project/qianghuaxuexi/public/kernel_pilot_public/moe_swiglu_cute/`.

```bash
export CUDA_HOME=/usr/local/cuda-13.0; export CUTE_DSL_ARCH=sm_90a
python src/swiglu_gemm.py --mnkl 1024,2048,1024,1 \
    --a_dtype BFloat16 --b_dtype BFloat16 --c_dtype BFloat16 --tolerance 3.0
```

Layout: `--mnkl M,N,K,L` where M=tokens, N=Hff, K=hidden; A=`X`, B=`W_gate`, B2=`W_up`.

# Full-training-step profile — seq 4096 sparse config (H200, bf16)

Config: 2 layers, hidden 1024, moe_hidden 2048, seq 4096, E=4 top-k2, EP=1 (the "1.01×"
config). torch.profiler over 6 steps after warmup, kernel-only accounting (no aten
double-count). Logs: `prof_native.log` / `prof_cute.log`.

## Headline: the step is NOT attention-bound — it is framework/launch-bound

| metric (per step) | native | cute |
|---|---:|---:|
| wall time | ~16.6 ms | ~16.5 ms |
| **GPU kernel busy** | **9.9 ms** | **9.6 ms** |
| **GPU idle (launch/sync gaps)** | **~40%** | ~40% |
| kernel launches | **1030** | 954 |
| avg kernel duration | 9.6 µs | 10.1 µs |

~40% of the step the GPU is waiting for the CPU: ~1000 launches of ~10 µs kernels plus
host syncs (routing `tolist`, python dispatch). That, not any single kernel, is bottleneck #1.

## GPU-busy breakdown (kernel-only, per step)

| bucket | native | cute | launches/step (native) |
|---|---:|---:|---:|
| **elementwise/norm (copies, fills, adds, casts)** | **4.95 ms (50%)** | **3.70 ms (38%)** | **779** |
| optimizer (AdamW, `foreach=False`) | 1.57 ms (16%) | 1.55 ms | 24 |
| attention (flash fwd+bwd) | 1.34 ms (13.5%) | 1.35 ms | 14 |
| dense GEMM (cuBLAS: TP linears, vocab) | 1.33 ms (13%) | 1.01 ms | 71 |
| MoE route/scatter | 0.52 ms (5%) | 0.52 ms | 77 |
| expert MLP (CuTe fused) | — | **0.65 ms (6.7%), 6 launches** | — |

Top single items: AdamW 1.33 ms; flash-bwd 0.83 ms; then a long tail of 30-40×-per-step
elementwise/copy/fill kernels. Our fused expert MLP is small and clean (4 fwd + 2 bwd
launches for both layers).

## Conclusions

1. **Bottleneck #1: launch/sync overhead** (~6.6 ms/step of GPU idle). Classic
   many-tiny-kernels regime of a small reduced model — per-layer fixed costs don't
   amortize over 2 layers × hidden 1024.
2. **Bottleneck #2: elementwise glue** (half of GPU busy time; 779 launches): bf16
   copies/casts, `fill_` (zero-ing), norm/reduce chains, grad-clip per-param reduces.
3. Attention is only 13.5% — the earlier "attention dominates at 4k" hypothesis was
   wrong (profile > guess): flash at seq 4096 / 2 layers is cheap.
4. The cute backend already removed 1.25 ms/step of elementwise (cat/silu/mul) and moved
   fc2 out of cuBLAS — that's exactly the measured wall win.
5. On a real-size model (61 layers, larger hidden), GEMM/attention shares grow and glue
   amortizes — these bottlenecks are reduced-model artifacts to first order.

## Ranked fixes (for this config)

1. **CUDA Graphs over the step** — directly attacks the 40% idle. Blockers: routing
   `hist.tolist()` host sync (graph-unsafe). With force_balance the histogram is constant →
   hoist it; our metadata path (pinned→GPU `copy_`) is capture-safe.
2. **`foreach=True` (or fused) AdamW** — the harness pins `foreach=False`; ~1.3 ms/step
   and 24→~4 launches.
3. Thin the elementwise tail: foreach grad-clip, fewer bf16↔fp32 casts, remove redundant
   `fill_`/copies in the reduced-model path.
4. Expert-MLP side: nothing further here (0.65 ms, 6 launches); next kernel-side gains
   only matter on expert-heavy shapes.

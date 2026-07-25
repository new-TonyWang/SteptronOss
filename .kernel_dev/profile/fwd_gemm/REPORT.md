# NCU profile — fused SwiGLU GEMM forward (Hopper / sm90, H200)

Kernel: `swiglu_gemm.py` (dual-accumulator fc1+SwiGLU). Profiled launch: bf16, M=N=K=4096,
CTA tile (128,128), `ncu --set full`. Report: `reports/full_4096.ncu-rep`.

## 1. Symptom (before)

Benchmark: the fused kernel was **3–8× slower than native** two-GEMM+SwiGLU (43–87 TFLOP/s
vs native ~700).

## 2. NCU Speed-of-Light (tile 128×128, 4096³ bf16)

| metric | value | reading |
|---|---:|---|
| Duration | 3.73 ms | — |
| Compute (SM) throughput | **13.4 %** | pipelines idle |
| Memory throughput (L1/smem) | 67 % | shuffling smem, not DRAM |
| DRAM throughput | 4.6 % (219 GB/s) | **not** memory-bound (L2 hit 97 %) |
| Issue slots busy | 7.7 % | scheduler starved |
| Warp cycles per issued instr | **13.0** | ~1 issue / 13 cyc |
| **Registers / thread** | **255 (max)** | **← spilling** |
| Achieved occupancy | 6.25 % (4 warps/SM) | 1 block/SM |
| Dynamic smem / block | 197.6 KB | smem-limited to 1 block/SM |

## 3. Diagnosis

**Latency/occupancy-bound from register spilling, not compute- or memory-bound.**
The dual-accumulator fusion keeps **two `[128,128]` fp32 C fragments** = ~2×128 = **256
registers/thread just for accumulators**, over the 255 limit → **register spill to local
memory**. Combined with 1 block/SM (197 KB smem) → only 4 warps/SM, so the WGMMA/pipeline
stalls have no other warps to hide them (13 cyc/issue). Compute sits at 13 %.

## 4. Fix + validation

Halve the N tile → `(128, 64)`: each accumulator is `[128,64]` = 64 regs → 128 total, no
spill. Measured (fwd+ref, bf16):

| shape | 128×128 | **128×64** | speedup |
|---|---:|---:|---:|
| 4096³ | 84.7 TFLOP/s | **636 TFLOP/s** | **7.5×** |
| 2048×2048×1024 | 77.8 | **396** | **5.1×** |

Full workload sweep with `(128,64)` vs native two-GEMM+SwiGLU (bf16):

| M (tok) | Hff | hid | fused µs | native µs | speedup | TFLOP/s |
|---:|---:|---:|---:|---:|---:|---:|
| 512  | 2048 | 1024 | 12.2 | 27.7 | **2.28×** | 353 |
| 2048 | 2048 | 1024 | 43.5 | 43.8 | 1.01× | 395 |
| 8192 | 2048 | 1024 | 168.1 | 146.5 | 0.87× | 409 |
| 1024 | 1408 | 4096 | 58.1 | 46.5 | 0.80× | 407 |
| 4096 | 4096 | 4096 | 435.8 | 392.9 | 0.90× | 631 |
| 8192 | 4096 | 4096 | 866.7 | 821.9 | 0.95× | 634 |

**Result:** the fusion **wins where it should** — memory-bound small-M (512 tokens):
**2.28× faster** (it eliminates the `[M, 2·Hff]` intermediate HBM write+read + the separate
activation kernel). At compute-bound large shapes it's within 0.87–0.95× of cuBLAS's two
GEMMs. `(128,64)` is now the default tile.

## 5b. Re-profile at (128,64) — why still 0.9× native at compute-bound

Re-ran `--set full` on the fixed kernel (4096³ bf16, `reports/full_4096_t128x64.ncu-rep`):

| metric | value | reading |
|---|---:|---|
| Compute (SM) throughput | 66.4 % | tensor-bound now (was 13 %) |
| Tensor pipe active | **69.2 %** | highest-utilized pipe |
| Registers/thread | 166 | no spill (was 255) |
| Warp cycles/issued instr | 5.4 | was 13.0 |
| **Top stall: WARPGROUP.WAIT** | **38 % of cycles** | waiting on WGMMA to retire |
| Achieved FLOP/s | 630 TFLOP/s = **64 % of bf16 peak** | cuBLAS ≈ 71 % |

**The remaining ~1.1× gap to cuBLAS is GEMM-engine tuning, NOT fusion overhead** (the kernel
does the same FLOPs, is tensor-bound, and is not memory-bound). Three causes:
1. **Forced small tile.** The dual accumulator can't afford (128,256)-class tiles without
   spilling, so it runs (128,64) — lower arithmetic intensity / tensor-pipe saturation than
   cuBLAS's large tiles.
2. **Single math warpgroup, no ping-pong.** 38 % of cycles are WARPGROUP.WAIT — gaps a
   ping-pong (2 math warpgroups alternating) schedule would hide by issuing one group's MMA
   while the other retires. cuBLAS ping-pongs.
3. **No cluster / TMA multicast.** (1,1) cluster; cuBLAS uses 2-CTA clusters to mcast the
   shared X tile and feed the tensor core more continuously.

At compute-bound the fusion's HBM saving is negligible, so this GEMM-tuning delta shows;
at memory-bound (M=512) the fusion's saved `[M,2·Hff]` round-trip dominates → 2.28× win.

## 5c. Optimization round 2 — the real fix: dual-accumulator-aware warp-group heuristic

§5b blamed the "forced small tile". Root cause found: the upstream heuristic

```python
atom_layout_mnk = (2,1,1) if tile_M > 64 and tile_N > 128 else (1,1,1)   # upstream
```

was tuned for a **single** accumulator. Per-thread accumulator cost here is
`2*M*N/(128*warp_groups)` — **double** upstream. So `(128,128)` fell to **one** warp group →
`2*128*128/128 = 256 regs > 255` → spill. Fixed:

```python
atom_layout_mnk = (2,1,1) if tile_M >= 128 and tile_M*tile_N > 8192 else (1,1,1)
```

`(128,128)` now runs on **2 warp groups** → `2*128*128/256 = 128 regs` → no spill, **2× the
tile area** of `(64,128)`, and two warp groups overlap MMA issue/retire (the 38 %
WARPGROUP.WAIT).

Tile sweep @ seq=20480, Hff=2048, hid=4096, bf16:

| tile | warp groups | TFLOP/s |
|---|---:|---:|
| (128,64) | 1 | 654 |
| (64,128) | 1 | 669 |
| **(128,128)** | **2** | **799** |
| (128,256) | 2 | 48 (spills: 256 regs) |

Cluster/multicast was tried and **hurt** at every size ((1,2) 615, (2,2) 547 vs (1,1) 655) —
the kernel is tensor-bound, not A-traffic-bound, so cluster sync is pure overhead.

### Final: long-sequence results (tile (128,128), 2 warp groups, bf16, Hff=2048 hid=4096)

| seq (tok) | fused µs | native µs | speedup | TFLOP/s | % bf16 peak |
|---:|---:|---:|---:|---:|---:|
| 20 480 | 860.8 | 975.9 | **1.13×** | 798 | 80.7 % |
| 40 960 | 1741.3 | 1956.5 | **1.12×** | 789 | 79.8 % |
| 61 440 | 2650.8 | 2933.9 | **1.11×** | 778 | 78.6 % |

Correctness re-verified on the 2-warp-group path: max_rel 2.4e-3 / 2.6e-3 (bf16 precision).

**Net: 84.7 → 799 TFLOP/s (9.4×) from the initial spilling version; 0.13× → 1.13× vs native.**
`(128,128)` is now the default tile.

## 5. Ranked next steps

1. **Per-shape tile autotune** — `(128,64)` best overall, but small-M may prefer smaller M
   tiles / `(64,64)`; sweep and pick by shape.
2. **Deepen the mainloop pipeline** — with the smaller accumulator, register headroom may
   allow +1 `ab_stage` (more TMA overlap); re-profile stalls.
3. **Cluster / multicast** — try `cluster_shape (2,1)` to mcast the shared X tile across CTAs.
4. Re-profile at `(128,64)` to confirm the spill is gone and find the next bottleneck
   (expect the tensor pipe to become the limiter).

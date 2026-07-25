"""Profile the FULL training step (seq=4096 sparse config) and bucket CUDA time.

Answers "where does the 16.5 ms go" for native vs cute backends: per-kernel table via
torch.profiler plus a category rollup (attention, dense GEMM, MoE expert MLP, scatter/
gather, optimizer, elementwise/norm, other).

Run (kernel_dev env, single GPU):
    torchrun --standalone --nproc-per-node=1 profile_train_4k.py --backend native
    torchrun --standalone --nproc-per-node=1 profile_train_4k.py --backend cute
"""

import argparse
import os
import re
import sys

import torch
import torch.distributed as dist

W = os.environ.get("MOE_W", "/inspire/hdd/project/qianghuaxuexi/public/kernel_pilot_public/moe_swiglu_cute")
for p in (W, W + "/tools", W + "/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark_te_training_step3p5 import (  # noqa: E402
    _configure, _initialize_non_degenerate, _loss, _make_batches,
)


class Args:
    model = "sparse"
    ep = 1
    layers = 2
    seq_len = 4096
    batch_size = 1
    vocab_size = 4096
    hidden_size = 1024
    ffn_hidden = 4096
    head_dim = 64
    num_experts = 4
    top_k = 2
    moe_hidden = 2048
    steps = 40
    warmup_steps = 10
    dataset_batches = 4
    lr = 2e-3
    grad_clip = 1.0
    model_seed = 1234
    data_seed = 5678


BUCKETS = [
    ("attention", re.compile(r"flash|attention|fmha|sdpa|softmax", re.I)),
    ("expert_mlp(cute)", re.compile(r"HopperGroupedGemmPersistentKernel|SwiGLUBackward|swiglu", re.I)),
    ("gemm(cublas)", re.compile(r"gemm|cutlass|nvjet|matmul|s16816|bf16_s|ampere_|sm90_", re.I)),
    ("optimizer", re.compile(r"adam|multi_tensor|foreach|lerp|amp_update", re.I)),
    ("moe_route/scatter", re.compile(r"scatter|gather|index|sort|cumsum|histogram|topk|bincount", re.I)),
    ("elementwise/norm", re.compile(r"elementwise|vectorized|norm|reduce|fill|copy|cat|silu|mul|add|cast|to_copy|clamp|where|CatArrayBatched", re.I)),
    ("nccl", re.compile(r"nccl", re.I)),
]


def bucket_of(name):
    for tag, pat in BUCKETS:
        if pat.search(name):
            return tag
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("native", "cute"), required=True)
    ns = ap.parse_args()
    args = Args()

    os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    from verify_te_linear_step3p5 import _init_dist_and_mesh
    _init_dist_and_mesh(tp=1, ep=args.ep)
    from steptronoss.initialize import set_mpu_random_seed
    set_mpu_random_seed(args.model_seed)

    cfg = _configure(args, use_te=False)
    cfg.tp_cfg.use_cute_fused_swiglu = ns.backend == "cute"
    model = cfg.build_model().cuda().bfloat16()
    _initialize_non_degenerate(model, args.model_seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.0, foreach=False)
    batches = _make_batches(args)

    def step(i):
        tokens, labels = batches[i % len(batches)]
        opt.zero_grad(set_to_none=True)
        with torch.profiler.record_function("FWD"):
            loss = _loss(model, tokens, labels)
        with torch.profiler.record_function("BWD"):
            loss.backward()
        with torch.profiler.record_function("CLIP"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        with torch.profiler.record_function("OPT"):
            opt.step()

    for i in range(8):
        step(i)
    torch.cuda.synchronize()

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False, with_stack=False,
    ) as prof:
        for i in range(6):
            step(i)
        torch.cuda.synchronize()

    evs = prof.key_averages()
    # ---- precise: kernel-only accounting (avoid aten-op double count) ----
    kern = [e for e in evs if e.self_device_time_total > 0 and not e.key.startswith("aten::")
            and e.key not in ("FWD", "BWD", "OPT", "CLIP")
            and "Memcpy" not in e.key and "Memset" not in e.key]
    ktot = sum(e.self_device_time_total for e in kern)
    nlaunch = sum(e.count for e in kern)
    print(f"\nKERNEL-ONLY: total {ktot/1000:.3f} ms /6 steps = {ktot/6000:.3f} ms/step, "
          f"launches {nlaunch} (= {nlaunch//6}/step), avg {ktot/max(nlaunch,1):.1f} us/kernel")
    kb = {}
    for e in kern:
        kb[bucket_of(e.key)] = kb.get(bucket_of(e.key), [0.0, 0])
        kb[bucket_of(e.key)][0] += e.self_device_time_total
        kb[bucket_of(e.key)][1] += e.count
    print("KERNEL-ONLY rollup:")
    for tag, (us, cnt) in sorted(kb.items(), key=lambda kv: -kv[1][0]):
        print(f"  {tag:22s} {us/6000:8.3f} ms/step  {us/ktot*100:5.1f}%  {cnt//6:5d} launches/step")
    print("top kernels (self CUDA us/step, launches/step):")
    for e in sorted(kern, key=lambda e: -e.self_device_time_total)[:18]:
        print(f"  {e.self_device_time_total/6:9.1f} us  {e.count//6:4d}x  {e.key[:80]}")
    # ---- phase totals from the record_function ranges (CPU-side wall attribution) ----
    print(f"\n########## backend={ns.backend} seq={args.seq_len} ##########")
    # ---- per-kernel top table ----
    print("\n===== top-25 by CUDA time =====")
    print(evs.table(sort_by="self_cuda_time_total", row_limit=25, max_name_column_width=70))
    # ---- category rollup over GPU kernels only ----
    tot = 0.0
    agg = {}
    for e in evs:
        cuda_us = getattr(e, "self_device_time_total", None)
        if cuda_us is None:
            cuda_us = e.self_cuda_time_total
        if cuda_us <= 0 or e.key.startswith(("FWD", "BWD", "OPT", "CLIP")):
            continue
        # only count device kernels/memops
        if getattr(e, "device_type", None) is not None and str(e.device_type) not in ("DeviceType.CUDA",):
            pass
        agg[bucket_of(e.key)] = agg.get(bucket_of(e.key), 0.0) + cuda_us
        tot += cuda_us
    print("\n===== CUDA-time rollup (6 steps) =====")
    for tag, us in sorted(agg.items(), key=lambda kv: -kv[1]):
        print(f"  {tag:22s} {us/1000:9.3f} ms  {us/tot*100:5.1f}%")
    print(f"  {'TOTAL':22s} {tot/1000:9.3f} ms  (per-step ≈ {tot/1000/6:.3f} ms)")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""A/B a full Step3.5 sparse training loop: native experts vs CuTe fused-SwiGLU experts.

Same harness/measurement contract as benchmark_te_training_step3p5.py (identical initial
weights, fixed dataset, AdamW, fwd+bwd+clip+step timing, loss-convergence curve); the only
difference between the two runs is `tp_cfg.use_cute_fused_swiglu` routing the MoE expert
fc1+SwiGLU through the custom variable-M tensormap-scheduler CuTe kernel.

Run (H200, kernel_dev env, kernel dir on sys.path or CUTE_SWIGLU_KERNEL_PATH set)::

    torchrun --standalone --nproc-per-node=1 \
        tools/benchmark_cute_training_step3p5.py --model sparse --ep 1 [shape args]
"""

import gc
import json

import torch
import torch.distributed as dist

from benchmark_te_training_step3p5 import (
    RunResult,
    _configure,
    _cpu_state_dict,
    _evaluate,
    _initialize_non_degenerate,
    _loss,
    _make_batches,
    _summarize,
    _distributed_scalar,
)


def _run_backend_cute(args, state, batches, *, use_cute: bool) -> RunResult:
    import statistics  # noqa: F401  (parity with harness imports)
    import time

    backend = "cute" if use_cute else "native"
    cfg = _configure(args, use_te=False)
    cfg.tp_cfg.use_cute_fused_swiglu = use_cute
    model = cfg.build_model().cuda().bfloat16()
    incompatible = model.load_state_dict(state, strict=True)
    assert not incompatible.missing_keys and not incompatible.unexpected_keys
    model.train()

    from steptronoss.model.common.moe_block import GroupedExperts

    cute_layers = sum(
        isinstance(m, GroupedExperts) and bool(getattr(m, "use_cute_fused_swiglu", False))
        for m in model.modules()
    )
    if use_cute and args.model == "sparse" and cute_layers != args.layers:
        raise RuntimeError(f"Expected {args.layers} CuTe expert layers, got {cute_layers}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, foreach=False,
    )

    initial_loss = _evaluate(model, batches)
    losses, eval_losses, step_ms = [], {0: initial_loss}, []
    eval_steps = {1, 2, 5, 10, 20, 30, 40, args.steps}
    for step in range(args.steps):
        tokens, labels = batches[step % len(batches)]
        torch.cuda.synchronize()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = _loss(model, tokens, labels)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000
        elapsed_ms = _distributed_scalar(elapsed_ms, op=dist.ReduceOp.MAX)
        losses.append(_distributed_scalar(float(loss.detach())))
        if step >= args.warmup_steps:
            step_ms.append(elapsed_ms)
        if (step + 1) in eval_steps:
            eval_losses[step + 1] = _evaluate(model, batches)

    del optimizer, model
    gc.collect()
    torch.cuda.empty_cache()
    return RunResult(
        backend=backend,
        initial_loss=initial_loss,
        losses=losses,
        eval_losses=eval_losses,
        step_ms=step_ms,
        te_linear_layers=0,
        te_expert_layers=cute_layers,
    )


def main() -> int:
    import argparse
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("dense", "sparse"), required=True)
    parser.add_argument("--ep", type=int, default=1)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--ffn-hidden", type=int, default=512)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--moe-hidden", type=int, default=128)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--dataset-batches", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--model-seed", type=int, default=1234)
    parser.add_argument("--data-seed", type=int, default=5678)
    args = parser.parse_args()

    os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    from verify_te_linear_step3p5 import _init_dist_and_mesh

    _init_dist_and_mesh(tp=1, ep=args.ep)
    from steptronoss.initialize import set_mpu_random_seed

    set_mpu_random_seed(args.model_seed)

    native_cfg = _configure(args, use_te=False)
    native_model = native_cfg.build_model().cuda().bfloat16()
    _initialize_non_degenerate(native_model, args.model_seed)
    initial_state = _cpu_state_dict(native_model)
    del native_model
    gc.collect()
    torch.cuda.empty_cache()

    batches = _make_batches(args)
    native = _run_backend_cute(args, initial_state, batches, use_cute=False)
    cute = _run_backend_cute(args, initial_state, batches, use_cute=True)
    native_summary = _summarize(native)
    cute_summary = _summarize(cute)

    report = {
        "model": args.model,
        "world_size": dist.get_world_size(),
        "ep": args.ep,
        "config": vars(args),
        "native": native_summary,
        "cute": cute_summary,
        "cute_step_speedup_median": (
            native_summary["step_ms"]["median"] / cute_summary["step_ms"]["median"]
        ),
        "final_loss_abs_diff": abs(native_summary["final_loss"] - cute_summary["final_loss"]),
    }
    if dist.get_rank() == 0:
        print("RESULT_JSON=" + json.dumps(report, sort_keys=True))
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

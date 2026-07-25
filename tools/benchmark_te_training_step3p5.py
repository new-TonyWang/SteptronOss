"""Compare native and Transformer Engine training on reduced Step3.5 models.

The benchmark reports end-to-end train-step latency (forward, CE loss,
backward, and AdamW update) and a fixed-data loss curve.  Run dense on one GPU
and sparse MoE with two-way EP, for example::

    python tools/benchmark_te_training_step3p5.py --model dense
    torchrun --standalone --nproc-per-node=2 \
      tools/benchmark_te_training_step3p5.py --model sparse --ep 2
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F

from verify_te_linear_step3p5 import _build_reduced_cfg, _init_dist_and_mesh


@dataclass
class RunResult:
    backend: str
    initial_loss: float
    losses: list[float]
    eval_losses: dict[int, float]
    step_ms: list[float]
    te_linear_layers: int
    te_expert_layers: int


def _configure(args, *, use_te: bool):
    cfg = _build_reduced_cfg(
        use_te_linear=use_te,
        tp=1,
        layers=args.layers,
        global_seq_length=args.seq_len,
    )
    cfg.parallel_cfg.expert_model_parallel_size = args.ep
    cfg.parallel_cfg.expert_tensor_parallel_size = 1
    cfg.tp_cfg.use_te_grouped_linear = use_te and args.model == "sparse"
    cfg.tp_cfg.use_te_grouped_swiglu = use_te and args.model == "sparse"
    cfg.hidden_size = args.hidden_size
    for attn_cfg in (cfg.attn_cfg, cfg.swa_cfg):
        attn_cfg.hidden_size = args.hidden_size
        attn_cfg.head_dim = args.head_dim
        attn_cfg.num_attention_heads = args.hidden_size // args.head_dim
        attn_cfg.num_attention_groups = 1
    cfg.ffn_cfg.hidden_size = args.hidden_size
    cfg.ffn_cfg.ffn_hidden_size = args.ffn_hidden
    cfg.ffn_cfg.moe_cfg.hidden_size = args.hidden_size
    cfg.tok_embed_cfg.hidden_size = args.hidden_size
    cfg.tok_embed_cfg.vocab_size = args.vocab_size
    cfg.out_embed_cfg.hidden_size = args.hidden_size
    cfg.out_embed_cfg.vocab_size = args.vocab_size

    moe_cfg = cfg.ffn_cfg.moe_cfg
    if args.model == "sparse":
        moe_cfg.moe_layer_list = list(range(args.layers))
        moe_cfg.moe_num_experts = args.num_experts
        moe_cfg.moe_top_k = args.top_k
        moe_cfg.moe_hidden_size = args.moe_hidden
        moe_cfg.share_expert_dim = 0
        moe_cfg.enable_auxiliary_loss_free_load_balance = False
        moe_cfg.moe_aux_loss_coef = 0.0
        # Exercise all local experts and avoid router-tie-dependent empty EP ranks.
        moe_cfg.force_balance = True
    else:
        moe_cfg.moe_layer_list = []
        moe_cfg.share_expert_dim = 0
    cfg.sanity_check()
    return cfg


def _initialize_non_degenerate(model: torch.nn.Module, seed: int) -> None:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim >= 2:
                param.normal_(mean=0.0, std=0.02, generator=generator)
            elif name.endswith("norm.weight"):
                param.fill_(1)
            else:
                param.zero_()


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _load_initial_state(model: torch.nn.Module, state: dict[str, torch.Tensor], *, use_te: bool) -> None:
    incompatible = model.load_state_dict(state, strict=not use_te)
    if not use_te:
        return
    bad_missing = [
        key
        for key in incompatible.missing_keys
        if ".te_linear.weight" not in key and not key.endswith("._extra_state")
    ]
    if bad_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Unexpected TE state mismatch: missing={bad_missing}, "
            f"unexpected={incompatible.unexpected_keys}"
        )


def _make_batches(args) -> list[tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.data_seed)
    batches = []
    for _ in range(args.dataset_batches):
        tokens = torch.randint(
            0,
            args.vocab_size,
            (args.batch_size, args.seq_len),
            generator=generator,
            dtype=torch.long,
        )
        # A deterministic token-wise target that is learnable from the input.
        labels = (tokens * 17 + 23).remainder(args.vocab_size)
        batches.append((tokens.cuda(non_blocking=True), labels.cuda(non_blocking=True)))
    return batches


def _loss(model, tokens, labels) -> torch.Tensor:
    logits = model(tokens)
    labels = labels.transpose(0, 1).contiguous()
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1))


def _distributed_scalar(value: float, op=dist.ReduceOp.SUM) -> float:
    tensor = torch.tensor(value, device="cuda", dtype=torch.float64)
    if dist.get_world_size() > 1:
        dist.all_reduce(tensor, op=op)
    if op == dist.ReduceOp.SUM:
        tensor /= dist.get_world_size()
    return float(tensor.cpu())


@torch.no_grad()
def _evaluate(model, batches) -> float:
    losses = [float(_loss(model, tokens, labels)) for tokens, labels in batches]
    return _distributed_scalar(statistics.fmean(losses))


def _run_backend(args, state, batches, *, use_te: bool) -> RunResult:
    backend = "te" if use_te else "native"
    cfg = _configure(args, use_te=use_te)
    model = cfg.build_model().cuda().bfloat16()
    _load_initial_state(model, state, use_te=use_te)
    model.train()

    from steptronoss.model.common.moe_block import GroupedExperts

    te_linear_layers = sum(bool(getattr(module, "use_te_linear", False)) for module in model.modules())
    te_expert_layers = sum(
        isinstance(module, GroupedExperts) and bool(getattr(module, "use_te_grouped_linear", False))
        for module in model.modules()
    )
    if use_te and te_linear_layers == 0:
        raise RuntimeError("TE run did not enable any dense TP Linear layer")
    if use_te and args.model == "sparse" and te_expert_layers != args.layers:
        raise RuntimeError(f"Expected {args.layers} TE Expert layers, got {te_expert_layers}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.0,
        foreach=False,
    )

    initial_loss = _evaluate(model, batches)

    losses: list[float] = []
    eval_losses: dict[int, float] = {0: initial_loss}
    step_ms: list[float] = []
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
        mean_loss = _distributed_scalar(float(loss.detach()))
        losses.append(mean_loss)
        if step >= args.warmup_steps:
            step_ms.append(elapsed_ms)
        completed_steps = step + 1
        if completed_steps in eval_steps:
            eval_losses[completed_steps] = _evaluate(model, batches)

    del optimizer, model
    gc.collect()
    torch.cuda.empty_cache()
    return RunResult(
        backend=backend,
        initial_loss=initial_loss,
        losses=losses,
        eval_losses=eval_losses,
        step_ms=step_ms,
        te_linear_layers=te_linear_layers,
        te_expert_layers=te_expert_layers,
    )


def _summarize(result: RunResult) -> dict:
    ordered = sorted(result.step_ms)
    checkpoint_steps = sorted({0, 1, 4, 9, len(result.losses) // 2 - 1, len(result.losses) - 1})
    return {
        "backend": result.backend,
        "te_linear_layers": result.te_linear_layers,
        "te_expert_layers": result.te_expert_layers,
        "step_ms": {
            "mean": statistics.fmean(result.step_ms),
            "median": statistics.median(result.step_ms),
            "p10": ordered[max(0, int(0.10 * (len(ordered) - 1)))],
            "p90": ordered[min(len(ordered) - 1, int(0.90 * (len(ordered) - 1)))],
        },
        "initial_loss": result.initial_loss,
        "eval_loss_curve": {str(step): loss for step, loss in result.eval_losses.items()},
        "loss_checkpoints": {str(step + 1): result.losses[step] for step in checkpoint_steps},
        "final_loss": result.eval_losses[len(result.losses)],
    }


def main() -> int:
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

    if args.model == "dense" and args.ep != 1:
        raise ValueError("Dense benchmark should use --ep 1")
    if args.num_experts % args.ep:
        raise ValueError("num_experts must be divisible by EP")
    if args.hidden_size % args.head_dim:
        raise ValueError("hidden_size must be divisible by head_dim")
    if args.warmup_steps >= args.steps:
        raise ValueError("warmup_steps must be less than steps")

    os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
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
    native = _run_backend(args, initial_state, batches, use_te=False)
    te = _run_backend(args, initial_state, batches, use_te=True)
    native_summary = _summarize(native)
    te_summary = _summarize(te)

    report = {
        "model": args.model,
        "world_size": dist.get_world_size(),
        "ep": args.ep,
        "config": vars(args),
        "native": native_summary,
        "te": te_summary,
        "te_step_speedup_median": (
            native_summary["step_ms"]["median"] / te_summary["step_ms"]["median"]
        ),
        "final_loss_abs_diff": abs(native_summary["final_loss"] - te_summary["final_loss"]),
    }
    if dist.get_rank() == 0:
        print("RESULT_JSON=" + json.dumps(report, sort_keys=True))

    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

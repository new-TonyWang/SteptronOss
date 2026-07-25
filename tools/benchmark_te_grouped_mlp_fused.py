"""Benchmark / prove the TE grouped-MLP fusion status for MoE experts on the current GPU.

Background
----------
The MoE-expert MLP is GroupedLinear (fc1) -> SwiGLU -> GroupedLinear (fc2).  NVIDIA
Transformer Engine (>= 2.14) exposes an ops API whose fuser *can* collapse this pattern into
a single fused kernel, ``ForwardGroupedMLP_CuTeGEMMSwiGLU_MXFP8``.  That fused op, however, is
gated:

    transformer_engine/pytorch/ops/fused/forward_grouped_mlp.py
        is_supported():
            NVTE_CUTEDSL_FUSED_GROUPED_MLP > 0        # opt-in env flag
            get_device_compute_capability()[0] == 10  # Blackwell / sm100 ONLY
            cuDNN frontend supported
            (MXFP8 recipe)

On Hopper (sm90, e.g. H200) ``compute_capability`` is (9, 0), so ``is_supported()`` returns
False no matter what and ``te.ops.Sequential(GroupedLinear, ScaledSwiGLU, GroupedLinear)``
falls back to three separate ops -- i.e. there is NO fused GEMM+SwiGLU path in BF16 on Hopper,
and TE cannot beat a native grouped-GEMM MLP for the experts.

This script verifies that empirically on whatever GPU it runs on:
  1. prints ``ForwardGroupedMLP.is_supported()`` (with the CUTEDSL flag forced on),
  2. prints the realized ``te.ops.Sequential`` fusion plan (1 fused op => FUSED, 3 => fallback),
  3. checks the TE ops path matches a native grouped-MLP numerically,
  4. times native vs. TE (fwd+bwd) across a few expert shapes.

Run it via the H200 infra (see the h200-infra skill), e.g. on an env with transformer_engine
>= 2.14 and torch >= 2.8 (needs torch._grouped_mm for the native baseline):

    python tools/benchmark_te_grouped_mlp_fused.py
"""

import os
import time

import torch
import torch.nn.functional as F

os.environ.setdefault("NVTE_CUTEDSL_FUSED_GROUPED_MLP", "1")  # force-on to isolate the cc gate

import transformer_engine.pytorch as te  # noqa: E402
from transformer_engine.pytorch import ops as teops  # noqa: E402
from transformer_engine.pytorch.ops.fuser import OperationFuser  # noqa: E402

DEV = torch.device("cuda")
DT = torch.bfloat16

# (hidden, moe_hidden, num_local_experts, tokens_per_expert)
SHAPES = [
    (1024, 2048, 8, 512),
    (4096, 4096, 8, 1024),
]


def build_te_seq(num_experts, hidden, moe_hidden):
    return teops.Sequential(
        teops.GroupedLinear(num_experts, hidden, 2 * moe_hidden, bias=False, dtype=DT, device=DEV),
        teops.ScaledSwiGLU(),
        teops.GroupedLinear(num_experts, moe_hidden, hidden, bias=False, dtype=DT, device=DEV),
    )


def fusion_plan(seq, group_sizes, scale):
    """Return the class names of the realized forward ops for the Sequential."""
    seq._module_groups = seq._make_module_groups(list(seq._modules.values()))
    tokens = int(group_sizes.sum())
    x = torch.randn(tokens, seq._modules["0"].in_features, device=DEV, dtype=DT)
    with torch.no_grad():
        seq(x, group_sizes, scale, group_sizes)
    plan = []
    for grp in seq._module_groups:
        if isinstance(grp, OperationFuser):
            plan.extend(type(op).__name__ for op, _ in grp._forward_ops)
    return plan


def native_grouped_mlp(x, w1, w2, offs, scale):
    h = torch._grouped_mm(x, w1, offs=offs)
    gate, up = h.chunk(2, dim=-1)
    act = (F.silu(gate) * up) * scale.unsqueeze(-1).to(x.dtype)
    return torch._grouped_mm(act, w2, offs=offs)


def bench(fn, iters=30, warmup=10):
    for _ in range(warmup):
        fn().float().pow(2).mean().backward()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn().float().pow(2).mean().backward()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3  # ms


def main():
    from transformer_engine.pytorch.ops.fused.forward_grouped_mlp import (
        ForwardGroupedMLP_CuTeGEMMSwiGLU_MXFP8 as FGM,
    )

    cc = torch.cuda.get_device_capability(0)
    print(f"device: {torch.cuda.get_device_name(0)}  compute_capability: {cc}")
    print(f"NVTE_CUTEDSL_FUSED_GROUPED_MLP = {os.environ['NVTE_CUTEDSL_FUSED_GROUPED_MLP']}")
    print(f"ForwardGroupedMLP_CuTeGEMMSwiGLU_MXFP8.is_supported() = {FGM.is_supported()}  "
          f"(True only on Blackwell/sm100 + MXFP8)")
    has_gmm = hasattr(torch, "_grouped_mm")
    print(f"torch._grouped_mm available (native baseline): {has_gmm}")

    for hidden, moe_hidden, num_experts, tpe in SHAPES:
        tokens = num_experts * tpe
        sizes = [tpe] * num_experts
        group_sizes = torch.tensor(sizes, device=DEV, dtype=torch.int32)
        offs = torch.cumsum(group_sizes, 0).to(torch.int32)
        scale = torch.rand(tokens, device=DEV, dtype=torch.float32) + 0.5
        print(f"\n===== hidden={hidden} moe_hidden={moe_hidden} experts={num_experts} "
              f"tokens={tokens} =====")

        seq = build_te_seq(num_experts, hidden, moe_hidden)
        plan = fusion_plan(seq, group_sizes, scale)
        print(f"  te.ops.Sequential plan: {plan} => "
              f"{'FUSED' if len(plan) == 1 else 'UNFUSED (fallback)'}")

        # numerical equivalence: pull TE weights into native grouped_mm layout [G, K, N]
        if has_gmm:
            def stack(gl, out_features):
                ws = [getattr(gl, f"weight{g}").detach().t().contiguous()
                      for g in range(num_experts)]
                return torch.stack(ws, 0)

            w1 = stack(seq._modules["0"], 2 * moe_hidden).requires_grad_()
            w2 = stack(seq._modules["2"], hidden).requires_grad_()
            x = torch.randn(tokens, hidden, device=DEV, dtype=DT)
            with torch.no_grad():
                y_te = seq(x, group_sizes, scale, group_sizes)
                y_nat = native_grouped_mlp(x, w1, w2, offs, scale)
            diff = (y_te.float() - y_nat.float()).abs().max().item()
            rel = diff / y_nat.float().abs().max().item()
            print(f"  TE vs native max_abs_diff={diff:.3e} rel={rel:.2e} "
                  f"({'MATCH' if rel < 5e-2 else 'MISMATCH'})")

            xn = torch.randn(tokens, hidden, device=DEV, dtype=DT, requires_grad=True)
            t_native = bench(lambda: native_grouped_mlp(xn, w1, w2, offs, scale))
        else:
            t_native = float("nan")

        xt = torch.randn(tokens, hidden, device=DEV, dtype=DT, requires_grad=True)
        t_te = bench(lambda: seq(xt, group_sizes, scale, group_sizes))
        print(f"  native grouped-MLP fwd+bwd: {t_native:.3f} ms")
        print(f"  TE ops.Sequential fwd+bwd : {t_te:.3f} ms")
        if t_native == t_native:  # not NaN
            print(f"  native/TE = {t_native / t_te:.3f}x  "
                  f"(TE {(t_te / t_native - 1) * 100:+.1f}% vs native)")


if __name__ == "__main__":
    main()

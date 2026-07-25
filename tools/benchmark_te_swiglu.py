"""Compare TE's fused SwiGLU kernel with the eager PyTorch expression."""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F


def _time_cuda(fn, *, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iters


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--hidden", type=int, default=1280)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    import transformer_engine.pytorch as te

    x = torch.randn(args.tokens, 2 * args.hidden, device="cuda", dtype=torch.bfloat16)
    te_swiglu = te.ops.SwiGLU()

    def native(inp):
        left, right = inp.chunk(2, dim=-1)
        return F.silu(left) * right

    ref = native(x)
    actual = te_swiglu(x)
    max_abs_diff = float((actual - ref).float().abs().max())
    if not torch.allclose(actual, ref, rtol=2e-2, atol=2e-2):
        raise AssertionError(max_abs_diff)

    native_fwd_us = _time_cuda(lambda: native(x), warmup=args.warmup, iters=args.iters)
    te_fwd_us = _time_cuda(lambda: te_swiglu(x), warmup=args.warmup, iters=args.iters)

    x_native = x.detach().requires_grad_(True)
    x_te = x.detach().requires_grad_(True)
    dy = torch.randn(args.tokens, args.hidden, device="cuda", dtype=torch.bfloat16)

    def native_fwd_bwd():
        native(x_native).backward(dy)
        x_native.grad = None

    def te_fwd_bwd():
        te_swiglu(x_te).backward(dy)
        x_te.grad = None

    native_fwd_bwd_us = _time_cuda(native_fwd_bwd, warmup=args.warmup, iters=args.iters)
    te_fwd_bwd_us = _time_cuda(te_fwd_bwd, warmup=args.warmup, iters=args.iters)

    print("shape", tuple(x.shape), "max_abs_diff", max_abs_diff)
    print(
        "forward_us",
        {"native": native_fwd_us, "te": te_fwd_us, "speedup": native_fwd_us / te_fwd_us},
    )
    print(
        "forward_backward_us",
        {
            "native": native_fwd_bwd_us,
            "te": te_fwd_bwd_us,
            "speedup": native_fwd_bwd_us / te_fwd_bwd_us,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

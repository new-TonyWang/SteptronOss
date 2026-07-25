"""End-to-end trainable fused-SwiGLU expert MLP (fc1 + SwiGLU) with a CuTe backward.

Forward:   out = silu(X @ Wg^T) * (X @ Wu^T)          gate/up = the two halves of X @ W1^T
Backward:  dgate,dup = SwiGLU_bwd(dOut, gate, up)      <-- CuTe fused element-wise kernel
           dX  = [dgate|dup] @ w1                      w1 = [Wg; Wu]  (packed fc1 weight)
           dW1 = [dgate|dup]^T @ X

The SwiGLU backward (the piece inference libraries don't provide) runs in CuTe DSL
(`swiglu_bwd.SwiGLUBackward`).  The two dgrad/wgrad GEMMs are plain matmuls here (marked
SCAFFOLD) and will be swapped for the CuTe grouped GEMM once the grouped port lands.

Validated on H200 by comparing dX / dW1 against torch autograd.
"""

import argparse

import torch

import cuda.bindings.driver as cuda_driver

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

from swiglu_bwd import SwiGLUBackward
from swiglu_gemm import HopperWgmmaGemmKernel

_CUTE_BWD_CACHE = {}
_CUTE_FWD_CACHE = {}

# Best config measured on H200 (see profile/fwd_gemm/REPORT.md): 799 TFLOP/s, 1.13x native.
_FWD_TILE = (128, 128)
_FWD_CLUSTER = (1, 1)


def _to_cute_3d(t, dtype):
    """[d0, d1] torch tensor -> cute tensor [d0, d1, 1] with d1 contiguous.

    Detached: this is called inside autograd.Function.forward/backward where gradients are
    handled explicitly, and dlpack refuses to export grad-requiring tensors.
    """
    ct = from_dlpack(t.detach().unsqueeze(-1), assumed_align=16).mark_layout_dynamic(leading_dim=1)
    ct.element_type = dtype
    return ct


def _fused_fwd_cute(x, wg, wu):
    """CuTe fused gate-up + SwiGLU with emitted intermediates.

    Returns (out, gate, up); gate/up are the raw pre-activation halves for the backward,
    written by the kernel epilogue (no extra GEMM, no recompute). M is padded to the CTA
    tile so the unpredicated gate/up stores are safe; outputs are sliced back.
    """
    M, K = x.shape
    N = wg.shape[0]
    pad = (-M) % _FWD_TILE[0]
    if pad:
        x = torch.nn.functional.pad(x, (0, 0, 0, pad))
    Mp = M + pad
    cdt = {torch.bfloat16: cutlass.BFloat16, torch.float16: cutlass.Float16}[x.dtype]
    out = torch.empty(Mp, N, device=x.device, dtype=x.dtype)
    gate = torch.empty(Mp, N, device=x.device, dtype=x.dtype)
    up = torch.empty(Mp, N, device=x.device, dtype=x.dtype)
    mA, mB, mB2, mC, mG, mU = (_to_cute_3d(t, cdt) for t in (x, wg, wu, out, gate, up))
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    key = (Mp, N, K, x.dtype)
    compiled = _CUTE_FWD_CACHE.get(key)
    if compiled is None:
        kern = HopperWgmmaGemmKernel(cutlass.Float32, _FWD_TILE, _FWD_CLUSTER, emit_h=True)
        compiled = cute.compile(kern, mA, mB, mB2, mC, mG, mU, stream)
        _CUTE_FWD_CACHE[key] = compiled
    compiled(mA, mB, mB2, mC, mG, mU, stream)
    if pad:
        out, gate, up = out[:M], gate[:M], up[:M]
    return out, gate, up


def _swiglu_bwd_cute(dout, gate, up, dgate=None, dup=None):
    """Run the CuTe fused SwiGLU-backward kernel: returns (dgate, dup).

    dgate/dup may be passed in as views of a preallocated [M, 2N] buffer so the caller can
    feed the dgrad/wgrad GEMMs directly without a torch.cat copy.
    """
    M, N = gate.shape
    if dgate is None:
        dgate = torch.empty_like(gate)
    if dup is None:
        dup = torch.empty_like(up)
    to_cute = lambda t: from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    mDgate, mDup, mDout, mGate, mUp = map(to_cute, (dgate, dup, dout, gate, up))
    key = (N, gate.dtype)
    compiled = _CUTE_BWD_CACHE.get(key)
    if compiled is None:
        compiled = cute.compile(SwiGLUBackward(N), mDgate, mDup, mDout, mGate, mUp)
        _CUTE_BWD_CACHE[key] = compiled
    compiled(mDgate, mDup, mDout, mGate, mUp)
    return dgate, dup


class FusedSwiGLUMLP(torch.autograd.Function):
    """fc1 + SwiGLU with a CuTe backward.  w1 is the packed [2*Hff, hidden] fc1 weight."""

    @staticmethod
    def forward(ctx, x, w1):
        # x: [M, K]  w1: [2N, K]  (w1 = [Wg; Wu], gate=first N rows, up=last N rows)
        n = w1.shape[0] // 2
        wg, wu = w1[:n].contiguous(), w1[n:].contiguous()
        # CuTe fused gate-up + SwiGLU; the epilogue also emits the raw gate/up halves so the
        # backward needs no h = x@w1^T recompute (that extra fc1 GEMM was the e2e loss).
        out, gate, up = _fused_fwd_cute(x.contiguous(), wg, wu)
        ctx.save_for_backward(x, w1, gate, up)
        return out

    @staticmethod
    def backward(ctx, dout):
        x, w1, gate, up = ctx.saved_tensors
        M, n = gate.shape
        # Write dgate/dup straight into the two halves of one [M, 2N] buffer -- this is
        # already laid out to match w1 = [Wg; Wu], so no torch.cat copy is needed.
        dgu = torch.empty(M, 2 * n, device=gate.device, dtype=gate.dtype)
        _swiglu_bwd_cute(dout.contiguous(), gate.contiguous(), up.contiguous(),
                         dgu[:, :n], dgu[:, n:])
        dx = dgu @ w1                            # SCAFFOLD GEMM  [M, K]
        dw1 = dgu.t() @ x                        # SCAFFOLD GEMM  [2N, K]
        return dx, dw1


def run(M, N, K, dtype):
    torch.manual_seed(0)
    dev = torch.device("cuda")
    x = torch.randn(M, K, device=dev, dtype=dtype) * (K ** -0.5)
    w1 = torch.randn(2 * N, K, device=dev, dtype=dtype) * (K ** -0.5)

    # our path
    xa = x.clone().requires_grad_()
    w1a = w1.clone().requires_grad_()
    out = FusedSwiGLUMLP.apply(xa, w1a)
    g = torch.randn_like(out)
    out.backward(g)

    # torch reference
    xr = x.clone().requires_grad_()
    w1r = w1.clone().requires_grad_()
    h = xr @ w1r.t()
    gate, up = h.chunk(2, dim=-1)
    out_ref = torch.nn.functional.silu(gate) * up
    out_ref.backward(g)

    def rel(a, b):
        return (a.float() - b.float()).abs().max().item() / (b.float().abs().max().item() + 1e-6)

    print(f"[M={M} N={N} K={K} {dtype}]")
    print(f"  out  max_rel={rel(out, out_ref):.3e}")
    print(f"  dX   max_rel={rel(xa.grad, xr.grad):.3e}")
    print(f"  dW1  max_rel={rel(w1a.grad, w1r.grad):.3e}")
    ok = all(rel(a, b) < 3e-2 for a, b in [(out, out_ref), (xa.grad, xr.grad), (w1a.grad, w1r.grad)])
    print("PASS" if ok else "FAIL")
    assert ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--M", type=int, default=1024)
    p.add_argument("--N", type=int, default=2048)
    p.add_argument("--K", type=int, default=1024)
    p.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16"])
    a = p.parse_args()
    tdt = {"fp16": torch.float16, "bf16": torch.bfloat16}[a.dtype]
    run(a.M, a.N, a.K, tdt)


# ---------------------------------------------------------------------------
# Batched (all experts in ONE kernel launch via the L dim) — balanced routing.
# ---------------------------------------------------------------------------

def _to_cute_batched(t, dtype):
    """[E, d0, d1] contiguous -> cute tensor (d0, d1, E), d1 contiguous."""
    ct = from_dlpack(t.detach().permute(1, 2, 0), assumed_align=16).mark_layout_dynamic(
        leading_dim=1
    )
    ct.element_type = dtype
    return ct


def _fused_fwd_cute_batched(xs, wg, wu):
    """xs: [E, m, K], wg/wu: [E, N, K]  ->  out/gate/up: [E, m, N].

    One kernel launch covering all experts (grid z = E). Requires equal m per expert
    (balanced routing) with m % tile_M == 0; caller pads.
    """
    E, m, K = xs.shape
    N = wg.shape[1]
    cdt = {torch.bfloat16: cutlass.BFloat16, torch.float16: cutlass.Float16}[xs.dtype]
    out = torch.empty(E, m, N, device=xs.device, dtype=xs.dtype)
    gate = torch.empty_like(out)
    up = torch.empty_like(out)
    mA, mB, mB2, mC, mG, mU = (_to_cute_batched(t, cdt) for t in (xs, wg, wu, out, gate, up))
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    key = ("batched", E, m, N, K, xs.dtype)
    compiled = _CUTE_FWD_CACHE.get(key)
    if compiled is None:
        kern = HopperWgmmaGemmKernel(cutlass.Float32, _FWD_TILE, _FWD_CLUSTER, emit_h=True)
        compiled = cute.compile(kern, mA, mB, mB2, mC, mG, mU, stream)
        _CUTE_FWD_CACHE[key] = compiled
    compiled(mA, mB, mB2, mC, mG, mU, stream)
    return out, gate, up


class FusedSwiGLUMLPBatched(torch.autograd.Function):
    """All-experts fc1+SwiGLU in one launch. xs: [E, m, K], w1: [E, 2N, K]."""

    @staticmethod
    def forward(ctx, xs, w1):
        E, m, K = xs.shape
        n = w1.shape[1] // 2
        pad = (-m) % _FWD_TILE[0]
        xs_p = torch.nn.functional.pad(xs, (0, 0, 0, pad)) if pad else xs
        wg = w1[:, :n].contiguous()
        wu = w1[:, n:].contiguous()
        out, gate, up = _fused_fwd_cute_batched(xs_p.contiguous(), wg, wu)
        if pad:
            out, gate, up = out[:, :m], gate[:, :m], up[:, :m]
        ctx.save_for_backward(xs, w1, gate, up)
        return out

    @staticmethod
    def backward(ctx, dout):
        xs, w1, gate, up = ctx.saved_tensors
        E, m, n = gate.shape
        dgu = torch.empty(E, m, 2 * n, device=gate.device, dtype=gate.dtype)
        # CuTe SwiGLU-bwd is 2-D element-wise: flatten the expert dim.
        _swiglu_bwd_cute(
            dout.reshape(E * m, n).contiguous(),
            gate.reshape(E * m, n).contiguous(),
            up.reshape(E * m, n).contiguous(),
            dgu.view(E * m, 2 * n)[:, :n],
            dgu.view(E * m, 2 * n)[:, n:],
        )
        dxs = torch.bmm(dgu, w1)                      # SCAFFOLD batched GEMM [E, m, K]
        dw1 = torch.bmm(dgu.transpose(1, 2), xs)      # SCAFFOLD batched GEMM [E, 2N, K]
        return dxs, dw1


def fused_swiglu_grouped(xs, w1, m_splits):
    """Variable-M grouped fc1+SwiGLU (masked/padded grouped GEMM, DeepGEMM-style).

    xs: [sum(m), K] expert-sorted scatter buffer; w1: [E, 2N, K]; m_splits: python ints.
    Each group is padded to a shared tile-aligned m_max and all experts run in ONE batched
    kernel launch. Padded rows are zero -> zero outputs and zero gradients, so semantics
    match the exact variable-M computation; autograd flows through pad/stack/slice.
    Wasted compute = sum(m_max - m_e); acceptable for moderate imbalance.
    """
    E = w1.shape[0]
    K = xs.shape[1]
    m_max = max(m_splits)
    m_pad = m_max + ((-m_max) % _FWD_TILE[0])
    groups = torch.split(xs, list(m_splits), dim=0)
    xb = xs.new_zeros(E, m_pad, K)
    xb = torch.stack(
        [torch.nn.functional.pad(g, (0, 0, 0, m_pad - g.shape[0])) for g in groups]
    )
    out = FusedSwiGLUMLPBatched.apply(xb, w1)          # [E, m_pad, N]
    return torch.cat([out[e, :m] for e, m in enumerate(m_splits)], dim=0)

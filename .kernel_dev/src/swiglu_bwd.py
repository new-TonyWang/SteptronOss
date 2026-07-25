# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# provenance: derived from CUTLASS examples/python/CuTeDSL/cute/hopper/kernel/
#   cta_norm/cta_norm.py (tag v4.6.1, BSD-3); the SwiGLU-backward math is new.
"""Fused SwiGLU backward (element-wise) in CuTe DSL — Hopper / sm90.

Given the fused-MLP fc1 activation  out = silu(gate) * up  (gate/up are the two halves of
X @ W1^T), the backward w.r.t. gate/up is:

    s      = sigmoid(gate)
    silu   = gate * s
    silu'  = s * (1 + gate * (1 - s))
    dup    = dOut * silu
    dgate  = dOut * up * silu'

This kernel fuses that whole element-wise chain into a single pass (one CTA per row,
vectorized 128-bit loads/stores).  Combined with two plain GEMMs it forms the trainable
backward of the fused-SwiGLU expert MLP that inference libraries do not provide.
"""

import argparse
from typing import Type

import torch

import cutlass
import cutlass.cute as cute
import cutlass.cute.math as cute_math
import cutlass.cute.testing as testing
from cutlass.cute.runtime import from_dlpack


class SwiGLUBackward:
    def __init__(self, N: int, threads_per_cta: int = 256):
        self.N = N  # Hff (gate/up width)
        self.elems_per_thread = 8
        self.warp_size = 32
        self.threads_per_cta = threads_per_cta
        self.warps_per_cta = (self.threads_per_cta + 31) // self.warp_size

    @cute.jit
    def __call__(
        self,
        mDgate: cute.Tensor,
        mDup: cute.Tensor,
        mDout: cute.Tensor,
        mGate: cute.Tensor,
        mUp: cute.Tensor,
    ):
        M, _ = mDout.shape
        atom_copy = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            mDout.element_type,
            num_bits_per_copy=128,
        )
        t_layout = cute.make_layout(self.threads_per_cta)
        v_layout = cute.make_layout(self.elems_per_thread)
        tiled_copy = cute.make_tiled_copy_tv(atom_copy, t_layout, v_layout)
        self.kernel(mDgate, mDup, mDout, mGate, mUp, tiled_copy).launch(
            grid=[M, 1, 1],
            block=[self.warps_per_cta * self.warp_size, 1, 1],
        )

    @cute.kernel
    def kernel(
        self,
        mDgate: cute.Tensor,
        mDup: cute.Tensor,
        mDout: cute.Tensor,
        mGate: cute.Tensor,
        mUp: cute.Tensor,
        tiled_copy: cute.TiledCopy,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        thr_copy = tiled_copy.get_slice(tidx)

        def row(m):
            return cute.local_tile(m, tiler=(1, self.N), coord=(bidx, 0))[0, None]

        tDout = thr_copy.partition_S(row(mDout))
        tGate = thr_copy.partition_S(row(mGate))
        tUp = thr_copy.partition_S(row(mUp))
        tDgate = thr_copy.partition_S(row(mDgate))
        tDup = thr_copy.partition_S(row(mDup))

        # predicate for N not divisible by (threads * elems_per_thread)
        pred = cute.make_rmem_tensor(cute.size(tDout, mode=[1]), cutlass.Boolean)
        for i in range(cute.size(pred)):
            offset = (i * self.threads_per_cta + tidx) * self.elems_per_thread
            pred[i] = offset < self.N

        rDout = cute.make_fragment_like(tDout)
        rGate = cute.make_fragment_like(tGate)
        rUp = cute.make_fragment_like(tUp)
        rDgate = cute.make_fragment_like(tDgate)
        rDup = cute.make_fragment_like(tDup)
        rDout.fill(0)
        rGate.fill(0)
        rUp.fill(0)

        for i in range(cute.size(tDout, mode=[1])):
            if pred[i]:
                cute.autovec_copy(tDout[None, i], rDout[None, i])
                cute.autovec_copy(tGate[None, i], rGate[None, i])
                cute.autovec_copy(tUp[None, i], rUp[None, i])

        # Fused SwiGLU backward in fp32.
        dout = rDout.load().to(cutlass.Float32)
        gate = rGate.load().to(cutlass.Float32)
        up = rUp.load().to(cutlass.Float32)
        s = cute_math.rcp(1.0 + cute_math.exp(-gate))
        silu = gate * s
        dsilu = s * (1.0 + gate * (1.0 - s))
        rDup.store((dout * silu).to(mDup.element_type))
        rDgate.store((dout * up * dsilu).to(mDgate.element_type))

        for i in range(cute.size(tDout, mode=[1])):
            if pred[i]:
                cute.autovec_copy(rDgate[None, i], tDgate[None, i])
                cute.autovec_copy(rDup[None, i], tDup[None, i])


def run(M: int, N: int, dtype: Type[cutlass.Numeric], tol: float = 3e-3):
    torch.manual_seed(0)
    tdt = {cutlass.Float16: torch.float16, cutlass.BFloat16: torch.bfloat16}[dtype]
    dev = torch.device("cuda")
    gate = torch.randn(M, N, device=dev, dtype=tdt)
    up = torch.randn(M, N, device=dev, dtype=tdt)
    dout = torch.randn(M, N, device=dev, dtype=tdt)

    # torch autograd reference
    g = gate.clone().float().requires_grad_()
    u = up.clone().float().requires_grad_()
    out = torch.nn.functional.silu(g) * u
    out.backward(dout.float())
    ref_dgate, ref_dup = g.grad, u.grad

    dgate = torch.empty_like(gate)
    dup = torch.empty_like(up)
    to_cute = lambda t: from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    mDgate, mDup, mDout, mGate, mUp = map(to_cute, (dgate, dup, dout, gate, up))

    kernel = SwiGLUBackward(N)
    compiled = cute.compile(kernel, mDgate, mDup, mDout, mGate, mUp)
    compiled(mDgate, mDup, mDout, mGate, mUp)
    torch.cuda.synchronize()

    def relerr(a, b):
        a = a.float(); b = b.float()
        return (a - b).abs().max().item() / (b.abs().max().item() + 1e-6)

    r_dgate = relerr(dgate, ref_dgate)
    r_dup = relerr(dup, ref_dup)
    print(f"[M={M} N={N} {dtype.__name__}] dgate max_rel={r_dgate:.3e}  dup max_rel={r_dup:.3e}")
    assert r_dgate < tol and r_dup < tol, "SwiGLU backward mismatch"
    print("PASS")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--M", type=int, default=1024)
    p.add_argument("--N", type=int, default=2048)
    p.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16"])
    a = p.parse_args()
    dt = {"fp16": cutlass.Float16, "bf16": cutlass.BFloat16}[a.dtype]
    run(a.M, a.N, dt)

"""Variable-M grouped fused SwiGLU (tensormap scheduler) with autograd.

Forward: ONE persistent kernel launch computes, for every expert group e with its own
token count m_e (no padding):   out_e = silu(x_e @ Wg_e^T) * (x_e @ Wu_e^T)
via swiglu_grouped_gemm.HopperGroupedGemmPersistentKernel. B/B2 tensormaps point straight
into the packed parameter w1[e, :N] / w1[e, N:] (row-major ⇒ contiguous): zero weight
copies. With grad enabled the epilogue also emits gate/up (their own TMA tensormaps), so
the backward needs no h recompute; no-grad (eval) forwards use a non-emitting compiled
variant that skips 2/3 of the epilogue stores.

Hot-path overhead is kept off the GPU timeline:
- strides are histogram-independent → filled once per (E, N, K) at cache creation;
- dims/ptrs staged in PINNED host buffers → truly async H2D copy_;
- per-expert pointers computed with integer arithmetic (no tensor-view .data_ptr() churn);
- compile cached by (E_active, exact cluster total, dtype, emit) — histogram changes only
  rebuild the small metadata copies, no recompile. The cluster total must be EXACT: the
  persistent scheduler walks linear ids 0..total-1 and overshooting sends CTAs into a
  pathological out-of-range group search.
"""

import torch

import cutlass
import cutlass.utils as utils
import cutlass.torch as cutlass_torch
import cutlass.cute as cute

from swiglu_grouped_gemm import (
    HopperGroupedGemmPersistentKernel,
    create_tensor_and_stride,
)

_TILE = (128, 128)
_CLUSTER = (1, 1)
_CACHE = {}
_META_CACHE = {}


def _ceil_div(a, b):
    return (a + b - 1) // b


def _get_compiled(E_active, total_clusters, dtype, stream, emit, fused=True):
    key = (E_active, total_clusters, dtype, emit, fused)
    ent = _CACHE.get(key)
    if ent is not None:
        return ent
    cdt = {torch.bfloat16: cutlass.BFloat16, torch.float16: cutlass.Float16}[dtype]
    kern = HopperGroupedGemmPersistentKernel(
        cutlass.Float32, _TILE, _CLUSTER,
        swizzle_size=1, raster_along_m=True,
        tensormap_update_mode=utils.TensorMapUpdateMode.SMEM,
        emit_h=emit,
        fused_swiglu=fused,
    )
    hw = utils.HardwareInfo()
    sm_count = hw.get_max_active_clusters(1)
    max_active = hw.get_max_active_clusters(_CLUSTER[0] * _CLUSTER[1])
    min_ab = 16 * 8 // cdt.width
    inits = tuple(
        create_tensor_and_stride(1, min_ab, min_ab, False, cdt)[2] for _ in range(4)
    )
    tm_shape = (
        sm_count,
        HopperGroupedGemmPersistentKernel.num_tensormaps,
        HopperGroupedGemmPersistentKernel.bytes_per_tensormap // 8,
    )
    tensormap, _tm_torch = cutlass_torch.cute_tensor_like(
        torch.empty(tm_shape, dtype=torch.int64), cutlass.Int64, is_dynamic_layout=False
    )
    dims = torch.zeros(E_active, 4, dtype=torch.int32)
    dims[:, 3] = 1
    dims_c, _d = cutlass_torch.cute_tensor_like(
        dims, cutlass.Int32, is_dynamic_layout=False, assumed_align=16)
    strides_c, _s = cutlass_torch.cute_tensor_like(
        torch.ones(E_active, 6, 2, dtype=torch.int32), cutlass.Int32,
        is_dynamic_layout=False, assumed_align=16)
    ptrs_c, _p = cutlass_torch.cute_tensor_like(
        torch.zeros(E_active, 6, dtype=torch.int64), cutlass.Int64,
        is_dynamic_layout=False, assumed_align=16)
    ia, ib, ib2, ic = inits
    compiled = cute.compile(
        kern, ia, ib, ib2, ic, E_active,
        dims_c, strides_c, ptrs_c, total_clusters, tensormap, max_active, stream,
    )
    ent = (compiled, tensormap, inits, _tm_torch)
    _CACHE[key] = ent
    return ent


def _get_meta(E, N, K, role="fc1"):
    """Persistent metadata buffers: cute-wrapped GPU tensors + pinned host staging.

    role "fc1": A[m,K] @ {Wg,Wu}[N,K]^T -> C/gate/up [m,N]  (contraction K)
    role "fc2": A[m,N'] @ W2[K2,N']^T -> C [m,K2] — caller passes (N=K2, K=N');
    the stride formula below is identical for both roles under that mapping.
    """
    key = (E, N, K, role)
    meta = _META_CACHE.get(key)
    if meta is not None:
        return meta
    dims_c, dims_t = cutlass_torch.cute_tensor_like(
        torch.zeros(E, 4, dtype=torch.int32), cutlass.Int32,
        is_dynamic_layout=False, assumed_align=16)
    strides_c, strides_t = cutlass_torch.cute_tensor_like(
        torch.zeros(E, 6, 2, dtype=torch.int32), cutlass.Int32,
        is_dynamic_layout=False, assumed_align=16)
    ptrs_c, ptrs_t = cutlass_torch.cute_tensor_like(
        torch.zeros(E, 6, dtype=torch.int64), cutlass.Int64,
        is_dynamic_layout=False, assumed_align=16)
    # Strides never change for fixed (N, K): A,B,C,B2,GATE,UP all row-major.
    strides_t.copy_(
        torch.tensor(
            [[[K, 1], [K, 1], [N, 1], [K, 1], [N, 1], [N, 1]]] * E, dtype=torch.int32
        )
    )
    # Ring of pinned staging slots: the async H2D may still be in flight when the next
    # layer's forward rewrites the host side, so never reuse the newest slots immediately.
    # (The GPU-side dims_t/ptrs_t need no ring: stream order serializes copy_ vs kernels.)
    pin_slots = []
    for _ in range(8):
        dims_pin = torch.zeros(E, 4, dtype=torch.int32, pin_memory=True)
        dims_pin[:, 1] = N
        dims_pin[:, 2] = K
        dims_pin[:, 3] = 1
        ptrs_pin = torch.zeros(E, 6, dtype=torch.int64, pin_memory=True)
        pin_slots.append((dims_pin, ptrs_pin))
    meta = {"gpu": (dims_c, dims_t, strides_c, ptrs_c, ptrs_t), "pin": pin_slots, "i": 0}
    _META_CACHE[key] = meta
    return meta


def _grouped_fwd(xs, w1, out, gate, up, active, stream, emit):
    """xs:[S,K] out:[S,N] w1:[E,2N,K] packed+contiguous; active: [(expert_idx, m>0)]."""
    S, K = xs.shape
    N = w1.shape[1] // 2
    E = len(active)
    esz = xs.element_size()
    row_x, row_o = K * esz, N * esz
    w1_stride = 2 * N * K * esz
    xs_b, w1_b, out_b = xs.data_ptr(), w1.data_ptr(), out.data_ptr()
    gate_b = gate.data_ptr() if emit else out_b
    up_b = up.data_ptr() if emit else out_b

    meta = _get_meta(E, N, K)
    dims_c, dims_t, strides_c, ptrs_c, ptrs_t = meta["gpu"]
    dims_pin, ptrs_pin = meta["pin"][meta["i"] % len(meta["pin"])]
    meta["i"] += 1
    total_tiles_m = 0
    off = 0
    for i, (e, m) in enumerate(active):
        dims_pin[i, 0] = m
        wb = w1_b + e * w1_stride
        ptrs_pin[i, 0] = xs_b + off * row_x
        ptrs_pin[i, 1] = wb
        ptrs_pin[i, 2] = out_b + off * row_o
        ptrs_pin[i, 3] = wb + N * K * esz
        ptrs_pin[i, 4] = gate_b + off * row_o
        ptrs_pin[i, 5] = up_b + off * row_o
        total_tiles_m += _ceil_div(m, _TILE[0])
        off += m
    total = total_tiles_m * _ceil_div(N, _TILE[1])

    compiled, tensormap, inits, _tm = _get_compiled(E, total, xs.dtype, stream, emit)
    dims_t.copy_(dims_pin, non_blocking=True)
    ptrs_t.copy_(ptrs_pin, non_blocking=True)
    ia, ib, ib2, ic = inits
    compiled(ia, ib, ib2, ic, dims_c, strides_c, ptrs_c, tensormap, stream)
    return out


class FusedSwiGLUMLPGrouped(torch.autograd.Function):
    """Variable-M fused fc1+SwiGLU over the expert-scattered buffer.

    xs: [S, K] expert-ordered scatter buffer; w1: [E, 2N, K]; hist: [E] token counts.
    """

    @staticmethod
    def forward(ctx, xs, w1, hist):
        import cuda.bindings.driver as cuda_driver

        n = w1.shape[1] // 2
        # requires_grad is visible on the ORIGINAL inputs even though grad-mode is
        # disabled inside Function.forward; no-grad (eval) passes skip gate/up emission.
        emit = bool(xs.requires_grad or w1.requires_grad)
        counts_all = hist.tolist()
        active = [(e, m) for e, m in enumerate(counts_all) if m > 0]
        S = xs.shape[0]
        out = torch.empty(S, n, device=xs.device, dtype=xs.dtype)
        gate = torch.empty(S, n, device=xs.device, dtype=xs.dtype) if emit else None
        up = torch.empty(S, n, device=xs.device, dtype=xs.dtype) if emit else None
        stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
        _grouped_fwd(
            xs.detach().contiguous(), w1.detach().contiguous(), out, gate, up,
            active, stream, emit,
        )
        if emit:
            ctx.save_for_backward(xs, w1, hist, gate, up)
        return out

    @staticmethod
    def backward(ctx, dout):
        # gate/up were emitted by the forward kernel: NO h recompute here.
        xs, w1, hist, gate, up = ctx.saved_tensors
        from fused_swiglu_autograd import _swiglu_bwd_cute

        S, n = gate.shape
        dgu = torch.empty(S, 2 * n, device=gate.device, dtype=gate.dtype)
        _swiglu_bwd_cute(dout.contiguous(), gate, up, dgu[:, :n], dgu[:, n:])
        dx = torch.empty_like(xs)
        dw1 = torch.zeros_like(w1)
        off = 0
        for e, m in enumerate(hist.tolist()):
            if m == 0:
                continue
            torch.mm(dgu[off:off + m], w1[e], out=dx[off:off + m])
            torch.mm(dgu[off:off + m].t(), xs[off:off + m], out=dw1[e])
            off += m
        return dx, dw1, None


def fused_swiglu_grouped(xs, w1, counts):
    """Functional entry: counts may be a python list or an int tensor."""
    if not torch.is_tensor(counts):
        counts = torch.tensor(counts, dtype=torch.int64, device=xs.device)
    return FusedSwiGLUMLPGrouped.apply(xs, w1, counts)


# ---------------------------------------------------------------------------
# fc2 as a plain-mode launch of the same tensormap-scheduler kernel, and the
# combined expert-MLP op (fc1+SwiGLU kernel -> fc2 kernel, one autograd node).
# ---------------------------------------------------------------------------

def _grouped_fc2_fwd(a, w2, y, active, stream):
    """y_e = a_e @ W2_e^T. a:[S,N] w2:[E,K2,N] y:[S,K2]; same operand layout class as fc1."""
    S, N = a.shape
    K2 = w2.shape[1]
    E = len(active)
    esz = a.element_size()
    row_a, row_y = N * esz, K2 * esz
    w2_stride = K2 * N * esz
    a_b, w2_b, y_b = a.data_ptr(), w2.data_ptr(), y.data_ptr()

    meta = _get_meta(E, K2, N, role="fc2")   # (N_out=K2, K_contraction=N)
    dims_c, dims_t, strides_c, ptrs_c, ptrs_t = meta["gpu"]
    dims_pin, ptrs_pin = meta["pin"][meta["i"] % len(meta["pin"])]
    meta["i"] += 1
    total_tiles_m = 0
    off = 0
    for i, (e, m) in enumerate(active):
        dims_pin[i, 0] = m
        ptrs_pin[i, 0] = a_b + off * row_a
        ptrs_pin[i, 1] = w2_b + e * w2_stride
        ptrs_pin[i, 2] = y_b + off * row_y
        # slots 3..5 (B2/gate/up) unused in plain mode
        total_tiles_m += _ceil_div(m, _TILE[0])
        off += m
    total = total_tiles_m * _ceil_div(K2, _TILE[1])

    compiled, tensormap, inits, _tm = _get_compiled(
        E, total, a.dtype, stream, emit=False, fused=False
    )
    dims_t.copy_(dims_pin, non_blocking=True)
    ptrs_t.copy_(ptrs_pin, non_blocking=True)
    ia, ib, ib2, ic = inits
    compiled(ia, ib, ib2, ic, dims_c, strides_c, ptrs_c, tensormap, stream)
    return y


class FusedExpertMLPGrouped(torch.autograd.Function):
    """Whole expert MLP over the scatter buffer: fc1+SwiGLU (fused kernel, gate/up
    emitted) followed by fc2 (plain-mode kernel) — two tensormap launches, one autograd
    node, no torch.cat / per-expert python GEMM loop in the forward.

    Note (training): `a` (fc1 output) must be kept for dW2 = dY^T @ a, so eliminating its
    HBM round-trip is not possible without recompute — this is op-level fusion.
    xs: [S,K]; w1: [E,2N,K]; w2: [E,K2,N]; hist: [E].
    """

    @staticmethod
    def forward(ctx, xs, w1, w2, hist):
        import cuda.bindings.driver as cuda_driver

        n = w1.shape[1] // 2
        K2 = w2.shape[1]
        emit = bool(xs.requires_grad or w1.requires_grad or w2.requires_grad)
        counts_all = hist.tolist()
        active = [(e, m) for e, m in enumerate(counts_all) if m > 0]
        S = xs.shape[0]
        a = torch.empty(S, n, device=xs.device, dtype=xs.dtype)
        gate = torch.empty(S, n, device=xs.device, dtype=xs.dtype) if emit else None
        up = torch.empty(S, n, device=xs.device, dtype=xs.dtype) if emit else None
        y = torch.empty(S, K2, device=xs.device, dtype=xs.dtype)
        stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
        xs_c = xs.detach().contiguous()
        _grouped_fwd(xs_c, w1.detach().contiguous(), a, gate, up, active, stream, emit)
        _grouped_fc2_fwd(a, w2.detach().contiguous(), y, active, stream)
        if emit:
            ctx.save_for_backward(xs, w1, w2, hist, gate, up, a)
        return y

    @staticmethod
    def backward(ctx, dy):
        xs, w1, w2, hist, gate, up, a = ctx.saved_tensors
        from fused_swiglu_autograd import _swiglu_bwd_cute

        S, n = gate.shape
        dy = dy.contiguous()
        da = torch.empty_like(a)
        dw2 = torch.zeros_like(w2)
        counts = hist.tolist()
        off = 0
        for e, m in enumerate(counts):
            if m == 0:
                continue
            torch.mm(dy[off:off + m], w2[e], out=da[off:off + m])          # [m,N]
            torch.mm(dy[off:off + m].t(), a[off:off + m], out=dw2[e])      # [K2,N]
            off += m
        dgu = torch.empty(S, 2 * n, device=gate.device, dtype=gate.dtype)
        _swiglu_bwd_cute(da, gate, up, dgu[:, :n], dgu[:, n:])
        dx = torch.empty_like(xs)
        dw1 = torch.zeros_like(w1)
        off = 0
        for e, m in enumerate(counts):
            if m == 0:
                continue
            torch.mm(dgu[off:off + m], w1[e], out=dx[off:off + m])
            torch.mm(dgu[off:off + m].t(), xs[off:off + m], out=dw1[e])
            off += m
        return dx, dw1, dw2, None


def fused_expert_mlp_grouped(xs, w1, w2, counts):
    """Functional entry for the whole expert MLP (fc1+SwiGLU+fc2)."""
    if not torch.is_tensor(counts):
        counts = torch.tensor(counts, dtype=torch.int64, device=xs.device)
    return FusedExpertMLPGrouped.apply(xs, w1, w2, counts)

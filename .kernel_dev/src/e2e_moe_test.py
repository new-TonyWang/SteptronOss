"""E2E test: SteptronOSS MoE expert path, native vs CuTe fused SwiGLU.

Native  = steptronoss.model.utils.moe_utils.routed_grouped_ffn (the repo's real expert path)
CuTe    = same scatter/gather + repo grouped_gemm for fc2, but fc1+SwiGLU via the fused
          CuTe kernel (FusedSwiGLUMLP, with the CuTe SwiGLU backward).
Checks forward + all gradients (dx, dw1, dw2) and times fwd+bwd.
"""
import sys, time, argparse, torch, torch.nn.functional as F
ROOT = "/inspire/hdd/project/qianghuaxuexi/public/kernel_pilot_public/moe_swiglu_cute"
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/src")
from steptronoss.model.utils.moe_utils import (histogram, index_compute, moe_scatter,
                                               moe_weighted_gather, routed_grouped_ffn, grouped_gemm)
from fused_swiglu_autograd import FusedSwiGLUMLP, FusedSwiGLUMLPBatched
from fused_swiglu_grouped_autograd import FusedSwiGLUMLPGrouped, fused_swiglu_grouped, fused_expert_mlp_grouped

def swiglu_act(h):
    n = h.shape[-1] // 2
    return F.silu(h[..., :n]) * h[..., n:]

def cute_path(w1, w2, x, ids, weights):
    E = w1.shape[0]
    hist = histogram(ids, E)
    sidx = index_compute(ids, hist)
    xs = moe_scatter(x, sidx)
    counts = hist.tolist()
    if len(set(counts)) == 1 and counts[0] > 0:
        # balanced routing: ALL experts in one fused kernel launch (L = expert batch dim)
        m = counts[0]
        a = FusedSwiGLUMLPBatched.apply(xs.view(E, m, -1), w1)
        # balanced fc2 as one batched GEMM as well (w2: [E, K, Hff])
        y = torch.bmm(a, w2.transpose(1, 2)).reshape(E * m, -1)
        return moe_weighted_gather(y, sidx, weights)
    else:
        # variable-M grouped: fc1+SwiGLU AND fc2 both in our tensormap-scheduler
        # kernels — one autograd op, no torch.cat / per-expert GEMM loop.
        y = fused_expert_mlp_grouped(xs, w1, w2, counts)
    return moe_weighted_gather(y, sidx, weights)

def build(T, K, Hff, E, topk, dev, dt):
    torch.manual_seed(0)
    x  = torch.randn(T, K, device=dev, dtype=dt) * (K ** -0.5)
    w1 = torch.randn(E, 2 * Hff, K, device=dev, dtype=dt) * (K ** -0.5)
    w2 = torch.randn(E, K, Hff, device=dev, dtype=dt) * (Hff ** -0.5)
    # balanced routing:每个 expert 拿到相同 token 数
    flat = torch.arange(T * topk, device=dev) % E
    if globals().get("UNBALANCED", False):
        # skewed histogram: expert e gets a different share
        S = T * topk
        w = torch.tensor([4.0, 2.0, 1.0, 1.0][:E] + [1.0] * max(0, E - 4))[:E]
        counts = (w / w.sum() * S).long(); counts[0] += S - counts.sum()
        flat = torch.cat([torch.full((int(c),), e) for e, c in enumerate(counts)])
        g = torch.Generator(device="cpu"); g.manual_seed(7)
        flat = flat[torch.randperm(S, generator=g)].to(dev)
    ids = flat.reshape(T, topk).to(torch.int32)
    wts = torch.rand(T, topk, device=dev, dtype=dt) + 0.5
    return x, w1, w2, ids, wts

def run_once(fn, x, w1, w2, ids, wts):
    xa, w1a, w2a = (t.clone().detach().requires_grad_() for t in (x, w1, w2))
    out = fn(w1a, w2a, xa, ids, wts)
    g = torch.ones_like(out)
    out.backward(g)
    return out, xa.grad, w1a.grad, w2a.grad

def timed(fn, x, w1, w2, ids, wts, iters=20):
    xa, w1a, w2a = (t.clone().detach().requires_grad_() for t in (x, w1, w2))
    def step():
        for t in (xa, w1a, w2a):
            t.grad = None
        out = fn(w1a, w2a, xa, ids, wts)
        out.backward(torch.ones_like(out))
    for _ in range(5): step()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters): step()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters

def rel(a, b):
    return (a.float() - b.float()).abs().max().item() / (b.float().abs().max().item() + 1e-6)

def _set_unbalanced(v):
    globals()["UNBALANCED"] = v

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--hidden", type=int, default=4096)
    p.add_argument("--hff", type=int, default=2048)
    p.add_argument("--experts", type=int, default=4)
    p.add_argument("--topk", type=int, default=2)
    a = p.parse_args()
    dev, dt = torch.device("cuda"), torch.bfloat16
    x, w1, w2, ids, wts = build(a.tokens, a.hidden, a.hff, a.experts, a.topk, dev, dt)
    native = lambda W1, W2, X, I, Wt: routed_grouped_ffn(W1, W2, swiglu_act, X, I, Wt)

    print(f"=== MoE expert e2e | tokens={a.tokens} hidden={a.hidden} Hff={a.hff} "
          f"experts={a.experts} topk={a.topk} bf16 ===")
    on, gxn, gw1n, gw2n = run_once(native, x, w1, w2, ids, wts)
    oc, gxc, gw1c, gw2c = run_once(cute_path, x, w1, w2, ids, wts)
    print("--- correctness (CuTe vs repo native) ---")
    for nm, c, n in [("out", oc, on), ("dx", gxc, gxn), ("dw1", gw1c, gw1n), ("dw2", gw2c, gw2n)]:
        print(f"  {nm:4s} max_rel={rel(c, n):.3e}")
    ok = all(rel(c, n) < 3e-2 for c, n in [(oc, on), (gxc, gxn), (gw1c, gw1n), (gw2c, gw2n)])
    print("  " + ("PASS" if ok else "FAIL"))
    def timed_fwd(fn, iters=20):
        xa, w1a, w2a = (t.clone().detach().requires_grad_() for t in (x, w1, w2))
        f = lambda: fn(w1a, w2a, xa, ids, wts)
        for _ in range(5): f()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(iters): f()
        e1.record(); torch.cuda.synchronize()
        return e0.elapsed_time(e1)/iters
    tn  = timed(native, x, w1, w2, ids, wts);  tc  = timed(cute_path, x, w1, w2, ids, wts)
    tnf = timed_fwd(native);                   tcf = timed_fwd(cute_path)
    print("--- speed (ms/step) ---")
    print(f"  fwd+bwd : native {tn:.3f}  cute {tc:.3f}   speedup {tn/tc:.2f}x")
    print(f"  fwd only: native {tnf:.3f}  cute {tcf:.3f}   speedup {tnf/tcf:.2f}x")
    print(f"  bwd est : native {tn-tnf:.3f}  cute {tc-tcf:.3f}   speedup {(tn-tnf)/(tc-tcf):.2f}x")

    # ---- unbalanced (variable-M grouped) ----
    _set_unbalanced(True)
    x, w1, w2, ids, wts = build(a.tokens, a.hidden, a.hff, a.experts, a.topk, dev, dt)
    from steptronoss.model.utils.moe_utils import histogram as _hist
    print(f"\n=== unbalanced routing | expert histogram = "
          f"{_hist(ids, a.experts).tolist()} ===")
    on, gxn, gw1n, gw2n = run_once(native, x, w1, w2, ids, wts)
    oc, gxc, gw1c, gw2c = run_once(cute_path, x, w1, w2, ids, wts)
    for nm, c, n in [("out", oc, on), ("dx", gxc, gxn), ("dw1", gw1c, gw1n), ("dw2", gw2c, gw2n)]:
        print(f"  {nm:4s} max_rel={rel(c, n):.3e}")
    ok2 = all(rel(c, n) < 3e-2 for c, n in [(oc, on), (gxc, gxn), (gw1c, gw1n), (gw2c, gw2n)])
    print("  " + ("PASS" if ok2 else "FAIL"))
    tn2 = timed(native, x, w1, w2, ids, wts); tc2 = timed(cute_path, x, w1, w2, ids, wts)
    print(f"  fwd+bwd: native {tn2:.3f}  cute {tc2:.3f}   speedup {tn2/tc2:.2f}x")

#!/usr/bin/env python3
"""Compare Hopper FP8 fast/periodic accumulation against an FP64 dot reference."""

import argparse
import json
import platform
from pathlib import Path

import torch


def make_case(name: str, m: int, n: int, k: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    if name == "random":
        a = torch.randn((m, k), generator=g) * 1.5
        b = torch.randn((k, n), generator=g) * 1.5
    elif name == "positive":
        a = torch.rand((m, k), generator=g) * 2
        b = torch.rand((k, n), generator=g) * 2
    elif name == "cancellation":
        # Large opposing partial sums followed by a small residual.
        a = torch.ones((m, k))
        b = torch.ones((k, n))
        b[k // 2 :] *= -1
        b[-max(16, k // 256) :] = 0.5
    elif name == "dynamic_range":
        # Small terms following large terms expose loss in a finite-width running sum.
        a = torch.ones((m, k))
        b = torch.full((k, n), 0.015625)
        b[: k // 8] = 128.0
    else:
        raise ValueError(name)
    return a, b


def metrics(got: torch.Tensor, ref: torch.Tensor):
    err = (got.double().cpu() - ref).abs()
    denom = ref.abs().clamp_min(1e-12)
    return {
        "max_abs_error": err.max().item(),
        "mean_abs_error": err.mean().item(),
        "max_rel_error": (err / denom).max().item(),
        "rmse": err.square().mean().sqrt().item(),
        "reference_max_abs": ref.abs().max().item(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/h200_fp8_results.jsonl")
    p.add_argument("--ks", default="128,512,2048,8192,32768")
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    schema = str(torch.ops.aten._scaled_mm.default._schema)
    header = {
        "record": "environment",
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "scaled_mm_schema": schema,
    }
    records = [header]
    print(json.dumps(header, ensure_ascii=False))

    # cuBLASLt on this stack supports E4M3 x E4M3. E5M2 x E5M2 is not a
    # supported operand pair, so it is deliberately excluded rather than
    # conflating an API limitation with an accumulator result.
    for dtype in (torch.float8_e4m3fn,):
        for case in ("random", "positive", "cancellation", "dynamic_range"):
            for k in map(int, args.ks.split(",")):
                for repeat in range(args.repeats):
                    a, b = make_case(case, 16, 16, k, 20260722 + repeat)
                    a8_cpu = a.to(dtype)
                    b8_cpu = b.to(dtype)
                    # Reference starts from the exactly dequantized FP8 operands.
                    ref = a8_cpu.float().double() @ b8_cpu.float().double()
                    a8 = a8_cpu.to(device)
                    # cuBLASLt expects the RHS in column-major layout.
                    b8 = b8_cpu.T.contiguous().T.to(device)
                    one = torch.ones((), dtype=torch.float32, device=device)
                    for fast in (False, True):
                        torch.cuda.synchronize()
                        got = torch._scaled_mm(
                            a8, b8, one, one,
                            out_dtype=torch.float32,
                            use_fast_accum=fast,
                        )
                        torch.cuda.synchronize()
                        rec = {
                            "record": "measurement", "dtype": str(dtype),
                            "case": case, "m": 16, "n": 16, "k": k,
                            "repeat": repeat, "use_fast_accum": fast,
                            **metrics(got, ref),
                        }
                        records.append(rec)
                        print(json.dumps(rec, ensure_ascii=False))
    out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in records) + "\n")


if __name__ == "__main__":
    main()

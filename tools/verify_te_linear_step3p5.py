"""Smoke-test Transformer Engine Linear inside a reduced Step3.5/StepFun model.

This intentionally keeps the model tiny and single-process friendly while using
real Step3p5 blocks and the production TP Linear classes.  It is meant to be run
on an NVIDIA GPU with Transformer Engine installed, e.g.:

    python tools/verify_te_linear_step3p5.py --require-te --backward
"""

from __future__ import annotations

import argparse
import os
import sys
import types

import torch
import torch.distributed as dist


def _init_dist_and_mesh(tp: int, ep: int = 1, etp: int = 1):
    from steptronoss.core.parallel_state import PM
    from steptronoss.exp.base_exp import ParallelConfig

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29501")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")) % torch.cuda.device_count())
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", world_size=int(os.environ["WORLD_SIZE"]), rank=int(os.environ["RANK"]))

    PM.initialize(backend="nccl")
    parallel_cfg = ParallelConfig()
    parallel_cfg.tensor_model_parallel_size = tp
    parallel_cfg.pipeline_model_parallel_size = 1
    parallel_cfg.context_parallel_size = 1
    parallel_cfg.expert_model_parallel_size = ep
    parallel_cfg.expert_tensor_parallel_size = etp
    parallel_cfg.virtual_pipeline_model_parallel_size = 1
    PM.set_mesh(parallel_cfg)


def _build_reduced_cfg(*, use_te_linear: bool, tp: int, layers: int, global_seq_length: int):
    from playground.pretrain.step3p5.step3p5_flash import Step3p5FlashModelConfig

    cfg = Step3p5FlashModelConfig()
    cfg.num_layers = layers
    cfg.swa_layer_list = [False] * layers
    cfg.hidden_size = 256
    cfg.params_dtype = torch.bfloat16
    cfg.recompute = False
    cfg.global_seq_length = global_seq_length
    cfg.micro_batch_size = 1

    cfg.parallel_cfg.tensor_model_parallel_size = tp
    cfg.parallel_cfg.pipeline_model_parallel_size = 1
    cfg.parallel_cfg.virtual_pipeline_model_parallel_size = 1
    cfg.parallel_cfg.context_parallel_size = 1
    cfg.parallel_cfg.expert_model_parallel_size = 1
    cfg.parallel_cfg.expert_tensor_parallel_size = 1

    cfg.tp_cfg.params_dtype = torch.bfloat16
    cfg.tp_cfg.sequence_parallel = False
    cfg.tp_cfg.async_tensor_model_parallel_allreduce = False
    cfg.tp_cfg.gradient_accumulation_fusion = False
    cfg.tp_cfg.use_te_linear = use_te_linear

    # Keep the attention small and regular.  Step3p5 uses GQA+optional gate.
    for attn in (cfg.attn_cfg, cfg.swa_cfg):
        attn.hidden_size = cfg.hidden_size
        attn.num_attention_heads = 4
        attn.num_attention_groups = 1
        attn.head_dim = 64
        attn.use_headwise_attn_gate = True
        attn.use_qkv_bias = False
        attn.use_sliding_window = False
        attn.sliding_window_size = None
        attn.qk_rope_head_dim = 64

    cfg.ffn_cfg.hidden_size = cfg.hidden_size
    cfg.ffn_cfg.ffn_hidden_size = 512
    cfg.ffn_cfg.swiglu_recompute_silu_out_proj = False
    cfg.ffn_cfg.moe_cfg.hidden_size = cfg.hidden_size
    cfg.ffn_cfg.moe_cfg.moe_layer_list = []
    cfg.ffn_cfg.moe_cfg.share_expert_dim = 0

    cfg.tok_embed_cfg.vocab_size = 1024
    cfg.tok_embed_cfg.hidden_size = cfg.hidden_size
    cfg.out_embed_cfg.vocab_size = 1024
    cfg.out_embed_cfg.hidden_size = cfg.hidden_size
    cfg.out_embed_cfg.fp32_lm_head_out = False
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--require-te", action="store_true")
    parser.add_argument("--fake-te", action="store_true", help="Inject a tiny torch-backed fake TE Linear for integration testing only.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this smoke test")

    if args.fake_te:
        class _FakeTELinear(torch.nn.Module):
            def __init__(self, in_features, out_features, **kwargs):
                super().__init__()
                self.in_features = in_features
                self.out_features = out_features

            def forward(self, input_, *, weight):
                return torch.nn.functional.linear(input_, weight)

        fake_te = types.ModuleType("transformer_engine")
        fake_te_pytorch = types.ModuleType("transformer_engine.pytorch")
        fake_te_pytorch.Linear = _FakeTELinear
        fake_te.pytorch = fake_te_pytorch
        sys.modules["transformer_engine"] = fake_te
        sys.modules["transformer_engine.pytorch"] = fake_te_pytorch
        print("TE import: using fake torch-backed Linear")

    try:
        import transformer_engine.pytorch as te  # noqa: F401

        print("TE import: OK")
    except Exception as exc:
        print(f"TE import: FAILED ({type(exc).__name__}: {exc})")
        if args.require_te:
            raise

    _init_dist_and_mesh(args.tp)

    from steptronoss.initialize import set_mpu_random_seed

    set_mpu_random_seed(1234)
    cfg = _build_reduced_cfg(use_te_linear=True, tp=args.tp, layers=args.layers, global_seq_length=args.seq_len)
    cfg.sanity_check()
    model = cfg.build_model().cuda().bfloat16()
    model.train(args.backward)

    te_linear_layers = [m for m in model.modules() if getattr(m, "use_te_linear", False)]
    print(f"TE-enabled TP linear layers: {len(te_linear_layers)}")
    if args.require_te and len(te_linear_layers) == 0:
        raise RuntimeError("No TP linear layer enabled the TE backend")

    input_ids = torch.arange(args.batch * args.seq_len, device="cuda", dtype=torch.long).view(args.batch, args.seq_len)
    input_ids = input_ids.remainder(cfg.tok_embed_cfg.vocab_size)
    logits = model(input_ids)
    loss = logits.float().square().mean()
    print("forward OK", "logits", tuple(logits.shape), "loss", float(loss.detach().cpu()))

    if args.backward:
        loss.backward()
        grad_params = sum(1 for p in model.parameters() if p.grad is not None)
        print("backward OK", "params_with_grad", grad_params)
        if grad_params == 0:
            raise RuntimeError("Backward produced no parameter gradients")

    if dist.is_initialized():
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

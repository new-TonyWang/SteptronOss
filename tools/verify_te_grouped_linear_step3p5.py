"""Run a reduced Step3.5 MoE model with real TE GroupedLinear experts.

Example on a CUDA host with Transformer Engine installed::

    python tools/verify_te_grouped_linear_step3p5.py --backward
"""

from __future__ import annotations

import argparse

import torch

from verify_te_linear_step3p5 import _build_reduced_cfg, _init_dist_and_mesh


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--ep", type=int, default=1)
    parser.add_argument("--backward", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this smoke test")

    import transformer_engine.pytorch as te

    print("TE import: OK", te.__file__)
    _init_dist_and_mesh(tp=1, ep=args.ep)

    from steptronoss.initialize import set_mpu_random_seed
    from steptronoss.model.common.moe_block import GroupedExperts

    set_mpu_random_seed(1234)
    cfg = _build_reduced_cfg(
        use_te_linear=False,
        tp=1,
        layers=args.layers,
        global_seq_length=args.seq_len,
    )
    cfg.parallel_cfg.expert_model_parallel_size = args.ep
    cfg.parallel_cfg.expert_tensor_parallel_size = 1
    cfg.tp_cfg.use_te_grouped_linear = True
    cfg.tp_cfg.use_te_grouped_swiglu = True
    moe_cfg = cfg.ffn_cfg.moe_cfg
    moe_cfg.moe_layer_list = list(range(args.layers))
    moe_cfg.moe_num_experts = args.num_experts
    moe_cfg.moe_top_k = args.top_k
    moe_cfg.moe_hidden_size = 128
    moe_cfg.share_expert_dim = 0
    moe_cfg.enable_auxiliary_loss_free_load_balance = False
    moe_cfg.moe_aux_loss_coef = 0.0
    # Ensure every EP rank receives tokens, independent of random router ties.
    moe_cfg.force_balance = True

    cfg.sanity_check()
    model = cfg.build_model().cuda().bfloat16()
    model.train(args.backward)
    # The production config intentionally uses zero-gamma RMSNorm.  Give the
    # reduced random-init smoke model a non-degenerate signal so Expert
    # forward/backward is numerically exercised rather than producing zeros.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim >= 2:
                param.normal_(mean=0.0, std=0.02)
            elif name.endswith("norm.weight"):
                param.fill_(1)

    experts = [m for m in model.modules() if isinstance(m, GroupedExperts)]
    assert len(experts) == args.layers, (len(experts), args.layers)
    assert all(m.use_te_grouped_linear for m in experts)
    assert all(isinstance(m.te_fc1, te.GroupedLinear) for m in experts)
    assert all(isinstance(m.te_fc2, te.GroupedLinear) for m in experts)
    assert all(m.use_te_grouped_swiglu for m in experts)
    assert all(isinstance(m.te_swiglu, te.ops.SwiGLU) for m in experts)

    expert_params = [
        p
        for module in experts
        for p in module.parameters()
        if getattr(p, "expert_model_parallel", False)
    ]
    expected_params = args.layers * (args.num_experts // args.ep) * 2
    assert len(expert_params) == expected_params, (len(expert_params), expected_params)
    print(
        "rank", torch.distributed.get_rank(),
        "TE GroupedLinear experts:",
        len(experts),
        "expert weight params:",
        len(expert_params),
    )

    # TE owns weight0..weightN parameters, but external checkpoints retain the
    # established packed experts.w1/experts.w2 schema.
    state = model.state_dict()
    assert any(key.endswith("experts.w1") for key in state)
    assert any(key.endswith("experts.w2") for key in state)
    assert not any("experts.te_fc1.weight" in key for key in state)
    assert not any("experts.te_fc2.weight" in key for key in state)
    model.load_state_dict(state, strict=True)
    print("rank", torch.distributed.get_rank(), "packed checkpoint roundtrip OK")

    input_ids = torch.arange(
        args.batch * args.seq_len,
        device="cuda",
        dtype=torch.long,
    ).view(args.batch, args.seq_len)
    input_ids.remainder_(cfg.tok_embed_cfg.vocab_size)
    logits = model(input_ids)
    loss = logits.float().square().mean()
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)
    print(
        "rank", torch.distributed.get_rank(),
        "forward OK", "logits", tuple(logits.shape), "loss", float(loss.detach().cpu())
    )

    # Load the packed TE checkpoint into the original grouped-GEMM model and
    # compare the complete Step3.5 MoE forward path, including EP dispatch.
    cfg.tp_cfg.use_te_grouped_linear = False
    native_model = cfg.build_model().cuda().bfloat16()
    native_model.load_state_dict(state, strict=True)
    native_model.train(args.backward)
    with torch.no_grad():
        native_logits = native_model(input_ids)
    max_abs_diff = float((logits.detach() - native_logits).float().abs().max())
    assert torch.allclose(logits.detach(), native_logits, rtol=5e-2, atol=5e-2), max_abs_diff
    print("rank", torch.distributed.get_rank(), "native parity OK", "max_abs_diff", max_abs_diff)
    del native_model, native_logits

    if args.backward:
        loss.backward()
        expert_grads = [p.grad for p in expert_params if p.grad is not None]
        assert len(expert_grads) == len(expert_params), (len(expert_grads), len(expert_params))
        assert all(torch.isfinite(g).all() for g in expert_grads)
        grad_l1 = sum(float(g.float().abs().sum()) for g in expert_grads)
        assert grad_l1 > 0, grad_l1
        print(
            "rank", torch.distributed.get_rank(),
            "backward OK", "expert params with grad", len(expert_grads), "grad_l1", grad_l1
        )

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

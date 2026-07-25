"""Copyright 2026 StepFun Inc. All Rights Reserved."""

from collections.abc import Callable
from functools import cached_property, partial

import torch
import torch.distributed as dist
import torch.nn.functional as F
from configurize import Config
from loguru import logger
from torch import nn
from torch.nn import functional as F

from steptronoss.core.parallel_state import PM
from steptronoss.core.tensor_parallel import checkpoint
from steptronoss.core.tensor_parallel.mappings import (
    gather_from_sequence_parallel_region,
    reduce_from_tensor_model_parallel_region,
    slice_to_sequence_parallel_region,
)
from steptronoss.exp.base_exp import MegatronTPConfig
from steptronoss.exp.ntp import MoePretrainMetricConfig
from steptronoss.model.utils import (
    MoEGateFunction,
    bind_aux_loss,
    histogram,
    routed_grouped_ffn,
)
from steptronoss.timers import timeit
from steptronoss.utils.metrics import GlobalMetrics

GlobalMetrics: MoePretrainMetricConfig


def activation_backward(pre_func_output, grad_input, detached_inputs):
    # calculate the backward of pre-function
    if isinstance(pre_func_output, torch.Tensor):
        pre_func_output = (pre_func_output,)
    torch.autograd.backward(pre_func_output, [grad_input])
    grads = tuple(inp.grad if isinstance(inp, torch.Tensor) else inp for inp in detached_inputs)
    return grads


class MoEConfig(Config):
    tp_cfg: MegatronTPConfig
    """Tensor-parallel config; provides params dtype and sequence-parallel flags."""
    hidden_size: int
    """Token hidden size used for gate input and expert weight shapes."""
    activation: Callable
    """Activation function between expert projections (e.g., SwiGLU)."""
    # use_moe: bool = False
    # moe_every_n_layer: int = 1
    moe_num_experts: int
    """Total number of experts globally; gate outputs this many logits."""
    moe_top_k: int
    """Number of experts selected per token by the router."""
    moe_aux_loss_coef: float
    """Scale applied to the router auxiliary loss."""
    moe_hidden_size: int
    """Hidden size of the expert MLP (inner dimension)."""
    fp32_gate_output: bool = False
    """Whether MoE gate output should be computed in fp32."""

    routed_scaling_factor: float
    """Final scaling applied to routed outputs after aux-loss binding."""
    enable_sigmoid_router: bool
    """Use sigmoid routing probabilities instead of softmax."""
    router_bias_update_rate: float
    """Update rate for router_balance_bias in aux-loss-free load balancing."""
    # moe_deepep_num_sms: int
    # """Number of SMs reserved for DeepEP kernels/dispatcher."""
    # fuse_moescatter_and_moecolumn: bool
    # """Enable fused scatter+column expert kernel path when available."""
    enable_auxiliary_loss_free_load_balance: bool
    """Track local tokens and apply router_balance_bias for load balancing."""
    norm_expert_weight: bool
    """Normalize top-k expert weights after routing."""
    force_balance: bool = False
    """Force equal token counts per expert by round-robin assignment."""

    moe_layer_list: list
    """Layer ids that use MoE; used to compute moe_layer_id."""

    share_expert_dim: int
    """Hidden size of the shared expert FFN in MoeShareExpertFFN."""

    def get_aux_loss_calib_scale(self):
        return 1

    def get_experts_swiglu_limit(self, layer_id):
        return None

    def get_shared_expert_swiglu_limit(self, layer_id: int):
        return None


class MoEGate(nn.Module):
    def __init__(
        self,
        dim: int,
        num_experts: int,
        sequence_parallel=False,
        fp32_output: bool = False,
    ):
        super().__init__()
        self.sequence_parallel = sequence_parallel
        self.fp32_output = fp32_output
        self.weight = torch.nn.Parameter(torch.empty(num_experts, dim, device=torch.cuda.current_device()))
        self.weight.sequence_parallel = sequence_parallel

    def forward(self, x):
        logits = MoEGateFunction.apply(x, self.weight, self.fp32_output)
        return logits


class GroupedExperts(torch.nn.Module):
    def __init__(self, cfg: MoEConfig, layer_id: int):
        super().__init__()
        self.layer_id = layer_id

        self.cfg = cfg

        self.swiglu_limit = cfg.get_experts_swiglu_limit(layer_id)
        if self.swiglu_limit:
            logger.warning(f"Layer {layer_id} using experts swiglu clip: {self.swiglu_limit}")

        self.activation = partial(self.cfg.activation, swiglu_limit=self.swiglu_limit)

        self.num_global_experts = cfg.moe_num_experts
        self.num_local_experts = cfg.moe_num_experts // PM.size_of("EP")

        self.use_te_grouped_linear = cfg.tp_cfg.use_te_grouped_linear
        self.use_te_grouped_mlp_fused = cfg.tp_cfg.use_te_grouped_mlp_fused
        self.use_cute_fused_swiglu = getattr(cfg.tp_cfg, "use_cute_fused_swiglu", False)
        if self.use_cute_fused_swiglu:
            assert not (self.use_te_grouped_linear or self.use_te_grouped_mlp_fused), (
                "use_cute_fused_swiglu is mutually exclusive with the TE expert backends"
            )
            assert self.swiglu_limit is None, (
                "use_cute_fused_swiglu does not support clipped SwiGLU (swiglu_limit)"
            )
            assert PM.size_of("ETP") == 1, "use_cute_fused_swiglu requires ETP=1"
        assert not (self.use_te_grouped_linear and self.use_te_grouped_mlp_fused), (
            "use_te_grouped_linear and use_te_grouped_mlp_fused are mutually exclusive"
        )

        if self.use_te_grouped_mlp_fused:
            self._build_te_grouped_mlp_ops()
            return

        if self.use_te_grouped_linear:
            self._build_te_grouped_linears()
            return

        self.w1 = torch.nn.Parameter(
            torch.empty(
                size=(
                    cfg.moe_num_experts // PM.size_of("EP"),
                    cfg.moe_hidden_size * 2 // PM.size_of("ETP"),
                    cfg.hidden_size,
                ),
                device=torch.cuda.current_device(),
                dtype=cfg.tp_cfg.params_dtype,
            )
        )
        self.w2 = torch.nn.Parameter(
            torch.empty(
                size=(
                    cfg.moe_num_experts // PM.size_of("EP"),
                    cfg.hidden_size,
                    cfg.moe_hidden_size // PM.size_of("ETP"),
                ),
                device=torch.cuda.current_device(),
                dtype=cfg.tp_cfg.params_dtype,
            )
        )

        self.w1.expert_model_parallel = True
        self.w2.expert_model_parallel = True

    def _build_te_grouped_linears(self):
        try:
            import transformer_engine.pytorch as te
        except ImportError as exc:
            raise RuntimeError(
                "MegatronTPConfig.use_te_grouped_linear=True requires transformer_engine"
            ) from exc

        etp_size = PM.size_of("ETP")
        common_kwargs = {
            "num_gemms": self.num_local_experts,
            "bias": False,
            "return_bias": False,
            "params_dtype": self.cfg.tp_cfg.params_dtype,
            # ETP communication remains owned by SteptronOSS.  GroupedLinear
            # only performs the local expert GEMMs on already-sharded shapes.
            "parallel_mode": None,
            "tp_size": 1,
            "device": torch.device("cuda", torch.cuda.current_device()),
        }
        self.te_fc1 = te.GroupedLinear(
            in_features=self.cfg.hidden_size,
            out_features=self.cfg.moe_hidden_size * 2 // etp_size,
            name=f"moe_layer_{self.layer_id}_experts_fc1",
            **common_kwargs,
        )
        self.te_fc2 = te.GroupedLinear(
            in_features=self.cfg.moe_hidden_size // etp_size,
            out_features=self.cfg.hidden_size,
            name=f"moe_layer_{self.layer_id}_experts_fc2",
            **common_kwargs,
        )
        self.use_te_grouped_swiglu = self.cfg.tp_cfg.use_te_grouped_swiglu
        if self.use_te_grouped_swiglu:
            if self.swiglu_limit is not None:
                logger.warning(
                    "Layer {} cannot use TE SwiGLU because its clipped SwiGLU "
                    "semantics differ; falling back to the model activation",
                    self.layer_id,
                )
                self.use_te_grouped_swiglu = False
            else:
                self.te_swiglu = te.ops.SwiGLU()

        # Expert parameters are reduced over EDP, not the dense DP group.
        # TE marks GroupedLinear weights as tensor-parallel even with
        # parallel_mode=None, so restore the parameter semantics used by the
        # existing packed w1/w2 implementation.
        for module in (self.te_fc1, self.te_fc2):
            for param in module.parameters():
                param.expert_model_parallel = True
                param.tensor_model_parallel = False

    def _build_te_grouped_mlp_ops(self):
        try:
            import transformer_engine.pytorch as te
        except ImportError as exc:
            raise RuntimeError(
                "MegatronTPConfig.use_te_grouped_mlp_fused=True requires transformer_engine"
            ) from exc
        if not hasattr(te, "ops") or not hasattr(te.ops, "Sequential"):
            raise RuntimeError(
                "transformer_engine.pytorch.ops.Sequential is unavailable; "
                "use_te_grouped_mlp_fused needs a TE build with the ops API (>= 2.14)"
            )
        if self.swiglu_limit is not None:
            raise RuntimeError(
                f"Layer {self.layer_id}: use_te_grouped_mlp_fused cannot honor a clipped "
                f"SwiGLU (swiglu_limit={self.swiglu_limit}); TE ScaledSwiGLU has no clip."
            )

        etp_size = PM.size_of("ETP")
        dtype = self.cfg.tp_cfg.params_dtype
        device = torch.device("cuda", torch.cuda.current_device())
        # te.ops.Sequential lets the TE fuser match the grouped-MLP pattern
        # (GroupedLinear -> ScaledSwiGLU -> GroupedLinear).  On Blackwell (sm100) + MXFP8
        # this collapses into ForwardGroupedMLP_CuTeGEMMSwiGLU_MXFP8; on Hopper (sm90) the
        # fuser falls back to three separate ops (is_supported() is False), so there is no
        # speedup over native BF16 -- kept for Blackwell / benchmarking.  ETP reduction and
        # the routing-weight application stay in SteptronOSS (see _forward_te_fused).
        self.te_mlp = te.ops.Sequential(
            te.ops.GroupedLinear(
                self.num_local_experts,
                self.cfg.hidden_size,
                self.cfg.moe_hidden_size * 2 // etp_size,
                bias=False,
                dtype=dtype,
                device=device,
            ),
            te.ops.ScaledSwiGLU(),
            te.ops.GroupedLinear(
                self.num_local_experts,
                self.cfg.moe_hidden_size // etp_size,
                self.cfg.hidden_size,
                bias=False,
                dtype=dtype,
                device=device,
            ),
        )
        for param in self.te_mlp.parameters():
            param.expert_model_parallel = True
            param.tensor_model_parallel = False

    def _forward_te_fused(self, x, token_expert_ids, token_weights):
        from steptronoss.model.utils.moe_utils import (
            histogram,
            index_compute,
            moe_scatter,
            moe_weighted_gather,
        )

        experts_histogram = histogram(token_expert_ids, self.num_local_experts)
        if experts_histogram.numel() == 0 or int(experts_histogram.sum().item()) == 0:
            return x * token_weights.sum()

        scatter_index = index_compute(token_expert_ids, experts_histogram)
        x = moe_scatter(x, scatter_index)
        # te.ops.GroupedLinear consumes a per-group token count; te.ops.ScaledSwiGLU consumes
        # a per-row scale.  SteptronOSS applies the routing weight in moe_weighted_gather (fc2
        # is linear+bias-free, so end-weighting == activation-weighting), hence a unit scale
        # here.  A unit scale still lets the Blackwell fused op match this op sequence.
        m_splits = experts_histogram.to(dtype=torch.int32)
        unit_scale = x.new_ones(x.shape[0], dtype=torch.float32)
        x = self.te_mlp(x, m_splits, unit_scale, m_splits)
        return moe_weighted_gather(x, scatter_index, token_weights)

    @staticmethod
    def _import_cute_fused_swiglu():
        try:
            from fused_swiglu_grouped_autograd import fused_expert_mlp_grouped
        except ImportError:
            import os
            import sys

            kernel_path = os.environ.get("CUTE_SWIGLU_KERNEL_PATH")
            if not kernel_path:
                raise RuntimeError(
                    "use_cute_fused_swiglu=True: put .kernel_dev/src on sys.path or set "
                    "CUTE_SWIGLU_KERNEL_PATH to the kernel source directory"
                )
            sys.path.insert(0, kernel_path)
            from fused_swiglu_grouped_autograd import fused_expert_mlp_grouped
        return fused_expert_mlp_grouped

    def _forward_cute(self, x, token_expert_ids, token_weights):
        from steptronoss.model.utils.moe_utils import (
            grouped_gemm,
            histogram,
            index_compute,
            moe_scatter,
            moe_weighted_gather,
        )

        experts_histogram = histogram(token_expert_ids, self.num_local_experts)
        if experts_histogram.numel() == 0 or int(experts_histogram.sum().item()) == 0:
            return x * token_weights.sum()

        fused_expert_mlp_grouped = self._import_cute_fused_swiglu()
        scatter_index = index_compute(token_expert_ids, experts_histogram)
        x = moe_scatter(x, scatter_index)
        # Whole expert MLP (fc1+SwiGLU fused kernel -> fc2 plain-mode kernel) as one
        # autograd op: two tensormap-scheduler launches, no per-expert loop or torch.cat;
        # w1/w2 are used packed and in place (tensormaps point into them, zero copies).
        x = fused_expert_mlp_grouped(x, self.w1, self.w2, experts_histogram)
        return moe_weighted_gather(x, scatter_index, token_weights)

    def _forward_te(self, x, token_expert_ids, token_weights):
        from steptronoss.model.utils.moe_utils import (
            histogram,
            index_compute,
            moe_scatter,
            moe_weighted_gather,
        )

        experts_histogram = histogram(token_expert_ids, self.num_local_experts)
        if experts_histogram.numel() == 0 or int(experts_histogram.sum().item()) == 0:
            return x * token_weights.sum()

        scatter_index = index_compute(token_expert_ids, experts_histogram)
        x = moe_scatter(x, scatter_index)
        # TE GroupedLinear expects host-visible Python split sizes.
        m_splits = experts_histogram.to(device="cpu", dtype=torch.int64).tolist()
        x = self.te_fc1(x, m_splits)
        if self.use_te_grouped_swiglu:
            x = self.te_swiglu(x)
        else:
            x = self.activation(x)
        x = self.te_fc2(x, m_splits)
        return moe_weighted_gather(x, scatter_index, token_weights)

    def _te_submodule(self, dotted_name):
        module = self
        for part in dotted_name.split("."):
            module = getattr(module, part)
        return module

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        if self.use_te_grouped_mlp_fused:
            # Keep the packed Expert checkpoint contract while the TE ops.Sequential owns one
            # 2-D Parameter per local expert (te_mlp.0.weight{i} / te_mlp.2.weight{i}).
            for packed_name, module_name in (("w1", "te_mlp.0"), ("w2", "te_mlp.2")):
                packed = state_dict.pop(prefix + packed_name, None)
                if packed is not None:
                    if packed.shape[0] != self.num_local_experts:
                        error_msgs.append(
                            f"{prefix + packed_name} has {packed.shape[0]} experts, "
                            f"expected {self.num_local_experts}"
                        )
                    else:
                        for expert_id, weight in enumerate(packed.unbind(0)):
                            state_dict[f"{prefix}{module_name}.weight{expert_id}"] = weight
            for extra_name in ("te_mlp.0", "te_mlp.1", "te_mlp.2"):
                state_dict.setdefault(
                    f"{prefix}{extra_name}._extra_state",
                    self._te_submodule(extra_name).get_extra_state(),
                )
        elif self.use_te_grouped_linear:
            # Keep the existing packed Expert checkpoint contract while TE
            # owns one 2-D Parameter per local expert internally.
            for packed_name, module_name in (("w1", "te_fc1"), ("w2", "te_fc2")):
                packed = state_dict.pop(prefix + packed_name, None)
                if packed is not None:
                    if packed.shape[0] != self.num_local_experts:
                        error_msgs.append(
                            f"{prefix + packed_name} has {packed.shape[0]} experts, "
                            f"expected {self.num_local_experts}"
                        )
                    else:
                        for expert_id, weight in enumerate(packed.unbind(0)):
                            state_dict[f"{prefix}{module_name}.weight{expert_id}"] = weight
                module = getattr(self, module_name)
                state_dict.setdefault(f"{prefix}{module_name}._extra_state", module.get_extra_state())
            if self.use_te_grouped_swiglu:
                state_dict.setdefault(
                    f"{prefix}te_swiglu._extra_state",
                    self.te_swiglu.get_extra_state(),
                )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)
        if not (self.use_te_grouped_linear or self.use_te_grouped_mlp_fused):
            return state

        if "prefix" in kwargs:
            prefix = kwargs["prefix"]
        elif len(args) >= 2:
            prefix = args[1]
        else:
            prefix = ""

        if self.use_te_grouped_mlp_fused:
            packed_map = (("w1", "te_mlp.0"), ("w2", "te_mlp.2"))
            extra_state_names = ("te_mlp.0", "te_mlp.1", "te_mlp.2")
        else:
            packed_map = (("w1", "te_fc1"), ("w2", "te_fc2"))
            extra_state_names = ("te_fc1", "te_fc2") + (
                ("te_swiglu",) if self.use_te_grouped_swiglu else ()
            )

        for packed_name, module_name in packed_map:
            weights = []
            for expert_id in range(self.num_local_experts):
                key = f"{prefix}{module_name}.weight{expert_id}"
                weights.append(state.pop(key))
            state[prefix + packed_name] = torch.stack(weights, dim=0)
        # TE's module bookkeeping is reconstructed when loading a packed
        # checkpoint and should not leak into the native Expert schema.
        for name in extra_state_names:
            state.pop(f"{prefix}{name}._extra_state", None)
        return state

    def forward(self, x: torch.FloatTensor, token_expert_ids, token_weights):
        if self.use_cute_fused_swiglu:
            x = self._forward_cute(x, token_expert_ids, token_weights)
        elif self.use_te_grouped_mlp_fused:
            x = self._forward_te_fused(x, token_expert_ids, token_weights)
        elif self.use_te_grouped_linear:
            x = self._forward_te(x, token_expert_ids, token_weights)
        else:
            x = routed_grouped_ffn(
                self.w1,
                self.w2,
                self.activation,
                x,
                token_expert_ids,
                token_weights,
            )

        x = reduce_from_tensor_model_parallel_region(x, group="ETP")
        return x


class MoEBlock(nn.Module):
    def __init__(self, cfg: MoEConfig, layer_id=0):
        super().__init__()
        self.cfg = cfg
        self.recompute_dis_activation = cfg.tp_cfg.distribute_saved_activations

        self.moe_top_k = cfg.moe_top_k

        self.sequence_parallel = cfg.tp_cfg.sequence_parallel

        self.moe_layer_id = cfg.moe_layer_list.index(layer_id)

        self.moe_aux_loss_coef = cfg.moe_aux_loss_coef

        self.gate = MoEGate(
            dim=cfg.hidden_size,
            num_experts=cfg.moe_num_experts,
            sequence_parallel=cfg.tp_cfg.sequence_parallel,
            fp32_output=cfg.fp32_gate_output,
        )

        self.experts = GroupedExperts(cfg=cfg, layer_id=layer_id)

        self.num_global_experts = cfg.moe_num_experts
        self.norm_expert_weight = cfg.norm_expert_weight

        # aux-loss free load balance
        self.router_balance_bias: torch.FloatTensor
        self.local_tokens_per_expert: torch.IntTensor
        if cfg.enable_auxiliary_loss_free_load_balance:
            self.register_buffer(
                "router_balance_bias",
                torch.zeros(cfg.moe_num_experts, dtype=torch.float32),
            )
            self.register_buffer(
                "local_tokens_per_expert",
                torch.zeros(cfg.moe_num_experts, dtype=torch.int32),
                persistent=False,
            )
        else:
            self.router_balance_bias = None
            self.local_tokens_per_expert = None

        self.micro_batch_count = 0
        self.indices_numel = None
        self.router_bias_update_rate = cfg.router_bias_update_rate

        self.use_sigmoid_router = self.cfg.enable_sigmoid_router

        # moe scaling factor
        self.routed_scaling_factor = self.cfg.routed_scaling_factor

    @timeit(level=2)
    def forward_router(self, logits: torch.FloatTensor):
        logits = logits.float()  # S, global_experts. where S is ONE full sample

        # Activation of logits
        if self.use_sigmoid_router:
            gate_prob = F.sigmoid(logits)
        else:
            gate_prob = F.softmax(logits, dim=1)

        # Select tokens & probs
        if self.cfg.enable_auxiliary_loss_free_load_balance:
            self.maintain_float32_router_balance_bias()
            # Use bias only for selecting indices
            _sorted_prob, _sorted_indices = torch.sort(
                gate_prob + self.router_balance_bias.unsqueeze(0), descending=True, stable=True
            )
            topk_expert_ids = _sorted_indices[:, : self.moe_top_k].contiguous()
            topk_prob = gate_prob.gather(1, topk_expert_ids)
        else:
            # Traditional: same probabilities for both selection and weights
            _sorted_prob, _sorted_indices = torch.sort(gate_prob, descending=True, stable=True)
            topk_expert_ids = _sorted_indices[:, : self.moe_top_k].contiguous()
            topk_prob = _sorted_prob[:, : self.moe_top_k]

        if self.cfg.force_balance:  # for debug only
            _total_slots = logits.size(0) * self.moe_top_k
            if self.moe_top_k > self.num_global_experts:
                raise ValueError("force_balance requires top_k <= num_experts")
            _base = torch.arange(_total_slots, device=logits.device, dtype=torch.int64)
            topk_expert_ids = (_base % self.num_global_experts).view(logits.size(0), self.moe_top_k)
            topk_expert_ids = topk_expert_ids.to(_sorted_indices.dtype, copy=False).contiguous()
            topk_prob = gate_prob.gather(1, topk_expert_ids)

        token_weights = topk_prob

        # Sigmoid router requires explicit normalization for stability
        if self.use_sigmoid_router:
            # assert self.norm_expert_weight, "must enable norm expert"
            token_weights = token_weights / (
                token_weights.sum(dim=-1, keepdim=True) + (1e-20 if self.router_balance_bias is not None else 0)
            )
            gate_prob = gate_prob / (
                gate_prob.sum(dim=-1, keepdim=True) + (1e-20 if self.router_balance_bias is not None else 0)
            )
        elif self.norm_expert_weight:
            token_weights = token_weights / (
                torch.sum(topk_prob, dim=-1, keepdim=True) + (1e-20 if self.router_balance_bias is not None else 0)
            )

        with timeit("moe-aux-loss", level=2):
            experts_histogram = histogram(topk_expert_ids, self.num_global_experts)

            ce = experts_histogram.clone()
            dist.all_reduce(ce, group=PM.group_of("TP"))
            dist.all_reduce(ce, group=PM.group_of("EP"))

            me = torch.mean(gate_prob, dim=0)

            # Track local tokens for aux-loss-free load balancing (training only) to update router_balance_bias
            if self.local_tokens_per_expert is not None:
                with torch.no_grad():
                    # If indices_numel is not initialized, set it once for consistency checks if needed later
                    if self.indices_numel is None:
                        self.indices_numel = topk_expert_ids.numel()
                    self.local_tokens_per_expert += experts_histogram
                    self.micro_batch_count += 1

            aux_loss = torch.sum(me * ce) * self.num_global_experts

        GlobalMetrics.router_logits_max.add(
            logits,
            iop=lambda x: x.detach().abs().max(),
            subname=f"layer{self.moe_layer_id}",
        )
        GlobalMetrics.router_logits_std.add(
            logits,
            iop=lambda x: x.detach().std(1).mean(),
            subname=f"layer{self.moe_layer_id}",
        )

        GlobalMetrics.moe_minp.add(
            gate_prob,
            iop=lambda x: x.detach().min(1).values.mean(),
            subname=f"layer{self.moe_layer_id}",
        )
        GlobalMetrics.moe_sumk.add(
            gate_prob,
            iop=lambda x: x.detach().gather(1, x.argsort(1, True)[:, : self.moe_top_k]).sum(1).mean(),
            subname=f"layer{self.moe_layer_id}",
        )
        GlobalMetrics.moe_std.add(
            gate_prob,
            iop=lambda x: x.detach().std(1).mean(),
            subname=f"layer{self.moe_layer_id}",
        )
        GlobalMetrics.moe_avg.add(
            gate_prob,
            iop=lambda x: x.detach().mean(1).mean(),
            subname=f"layer{self.moe_layer_id}",
        )
        GlobalMetrics.moe_max.add(
            gate_prob,
            iop=lambda x: x.detach().max(1).values.mean(),
            subname=f"layer{self.moe_layer_id}",
        )

        GlobalMetrics.expert_coef.add(
            experts_histogram,
            iop=lambda x: (x.max() / x.sum()).detach().item(),
            subname=f"layer{self.moe_layer_id}",
        )

        return topk_expert_ids, token_weights, aux_loss

    def forward_experts_tp(self, x, token_expert_ids, token_weights):
        if self.sequence_parallel:
            x = gather_from_sequence_parallel_region(x, "ETP")
            token_expert_ids = gather_from_sequence_parallel_region(token_expert_ids, "ETP")
            token_weights = gather_from_sequence_parallel_region(token_weights, "ETP")

        x = self.experts(x, token_expert_ids, token_weights)

        if self.sequence_parallel:
            x = slice_to_sequence_parallel_region(x, group="ETP")
        return x

    @cached_property
    def dispatcher(self):
        from steptronoss.model.ep_dispatcher.token_dispatcher import TokenDispatcher

        dispatcher = TokenDispatcher("EP", num_experts=self.cfg.moe_num_experts)
        return dispatcher

    def forward_experts_ep(self, x, token_expert_ids, token_weights):
        assert PM.size_of("ETP") == 1
        raw_token_count = len(x)

        with timeit("moe-token-dispatch", level=2):
            x, token_expert_ids, token_weights = self.dispatcher.dispatch(x, token_expert_ids, token_weights)

        GlobalMetrics.peak_to_avg_ratio.add(
            (token_expert_ids != -1).sum() / raw_token_count / self.cfg.moe_top_k, subname=f"layer{self.moe_layer_id}"
        )

        x = self.experts(x, token_expert_ids, token_weights)

        with timeit("moe-token-combine", level=2):
            x = self.dispatcher.combine(x)

        return x

    def forward(self, x: torch.FloatTensor, recompute: bool = False) -> torch.FloatTensor:
        S, B, C = x.shape
        x = x.reshape(-1, C)  # token-wise moe needs 2D input
        logits = self.gate(x)
        token_expert_ids, token_weights, aux_loss = self.forward_router(logits)

        if PM.size_of("EP") > 1:
            # use deepep
            assert PM.size_of("ETP") == 1, "Expert tensor parallel size should be 1"
            if recompute:
                output = checkpoint(
                    self.forward_experts_ep,
                    self.recompute_dis_activation,
                    x,
                    token_expert_ids,
                    token_weights,
                )
            else:
                output = self.forward_experts_ep(x, token_expert_ids, token_weights)
            aux_loss = aux_loss * self.moe_aux_loss_coef / PM.size_of("TP")
        else:
            assert PM.size_of("ETP") == 1, "ETP not supported yet."
            if recompute:
                output = checkpoint(
                    self.forward_experts_tp,
                    self.recompute_dis_activation,
                    x,
                    token_expert_ids,
                    token_weights,
                )
            else:
                output = self.forward_experts_tp(x, token_expert_ids, token_weights)
            aux_loss = aux_loss * self.moe_aux_loss_coef / PM.size_of("ETP")

        output = output.reshape(S, B, output.shape[-1])

        output = bind_aux_loss(output, aux_loss)
        output = output * self.routed_scaling_factor

        GlobalMetrics.moe_aux_loss.add(
            aux_loss,
            iop=lambda x: x.clone().detach(),
            subname=f"layer{self.moe_layer_id}",
        )
        return output

    # Hacky functions
    def maintain_float32_router_balance_bias(self):
        """
        Maintain the router_balance_bias in float32.

        When using bf16/fp16, the expert bias gets converted to lower precision in Float16Module.
        We keep it in float32 to avoid routing errors when updating the router_balance_bias.
        """
        if self.router_balance_bias is not None:
            if self.router_balance_bias.dtype != torch.float32:
                self.router_balance_bias.data = self.router_balance_bias.data.to(torch.float32)

    def _load_from_state_dict(self, *args, **kwargs):
        self.maintain_float32_router_balance_bias()  # switch to float32 before loading
        return super()._load_from_state_dict(*args, **kwargs)

    def state_dict(self, *args, **kwargs):
        self.maintain_float32_router_balance_bias()  # switch to float32 before saving
        return super().state_dict(*args, **kwargs)

    @staticmethod
    def update_router_balance_bias_per_gbs(models: nn.Module):
        """This shall be called for each step, with whole model as input"""
        moe_layers: list[MoEBlock] = []
        tokens_per_expert_list = []
        router_bias_list = []
        router_bias_update_rate_list = []

        for layer in models.modules():
            if (
                isinstance(layer, MoEBlock)
                and layer.cfg.enable_auxiliary_loss_free_load_balance
                and layer.router_balance_bias is not None
                and layer.micro_batch_count > 0
            ):
                moe_layers.append(layer)
                tokens_per_expert_list.append(layer.local_tokens_per_expert)
                router_bias_list.append(layer.router_balance_bias)
                router_bias_update_rate_list.append(layer.router_bias_update_rate)

        if not moe_layers:
            return

        # Stack tokens from all eligible MoE layers and reduce once to save communications
        stacked_tokens_per_expert = torch.stack(tokens_per_expert_list, dim=0)

        dist.all_reduce(stacked_tokens_per_expert, op=dist.ReduceOp.SUM, group=PM.group_of("ETP"))
        dist.all_reduce(stacked_tokens_per_expert, op=dist.ReduceOp.SUM, group=PM.group_of("EP"))

        dist.all_reduce(stacked_tokens_per_expert, op=dist.ReduceOp.SUM, group=PM.group_of("EDP"))

        stacked_tokens_per_expert = stacked_tokens_per_expert.float()

        updated_bias_list = []
        for tokens_per_expert, bias, update_rate in zip(
            stacked_tokens_per_expert, router_bias_list, router_bias_update_rate_list
        ):
            average_tokens = tokens_per_expert.mean(dim=-1, keepdim=True)
            offset = average_tokens - tokens_per_expert
            updated_bias_list.append(bias + torch.sign(offset) * update_rate)

        stacked_updated_bias = torch.stack(updated_bias_list, dim=0)

        # may be not needed
        dist.all_reduce(stacked_updated_bias, op=dist.ReduceOp.AVG, group=PM.group_of("DP"))

        for layer, updated_bias in zip(moe_layers, stacked_updated_bias):
            layer.router_balance_bias.copy_(updated_bias)
            layer.local_tokens_per_expert.zero_()
            layer.micro_batch_count = 0

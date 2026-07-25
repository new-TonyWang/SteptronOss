# StepTronOSS 架构图与模块关系

> 本文基于当前工作树梳理：`README_ZH.md`、`docs/MODULES.md`、`tools/mp_run.py`、`tools/build_scripts.py`、`steptronoss/exp/*`、`steptronoss/core/*`、`steptronoss/model/*`、`steptronoss/data/*`、`steptronoss/optimizer/*`、`steptronoss/checkpointing/*`、`steptronoss/generation/*`。

## 1. 总览图

![StepTronOSS architecture](architecture.png)

同一张图也保留了 SVG 版本：[`architecture.svg`](architecture.svg)。

## 2. 模块依赖总图

```mermaid
flowchart TB
  User["实验文件\nplayground/pretrain · sft · rlvr · eval"] --> Exp["配置层\nsteptronoss.exp"]
  User --> Tools["启动工具\ntools/mp_run.py\ntools/build_scripts.py"]
  Tools --> Roles["运行角色\ntrainer / router / vllm / generator / evaluator"]
  Roles --> Exp

  Exp --> Trainer["训练控制\nsteptronoss.core.trainers"]
  Exp --> Resource["资源编排\nResourceConfig / TaskSpec"]
  Exp --> InfCfg["推理/评测/RL 配置\nVLLMDeployConfig\nGenableEvalConfig\nFlowControllerConfig"]

  Trainer --> PM["分布式核心\nParallelManager PM\nTP/PP/DP/CP/EP/ETP/EDP/VPP"]
  Trainer --> Data["数据栈\nsteptronoss.data"]
  Trainer --> Model["模型栈\nsteptronoss.model"]
  Trainer --> Optim["优化器与梯度\nsteptronoss.optimizer"]
  Trainer --> Ckpt["检查点/权重\nsteptronoss.checkpointing"]
  Trainer --> Utils["横切能力\nutils / timers / metrics / logger"]

  Data --> Tok["Tokenizer / text_processing"]
  Data --> Model
  Model --> PM
  Model --> Kernels["可替换加速\noptimizable decorator\nflash-attn / DeepEP / grouped_gemm"]
  Optim --> Model
  Ckpt --> Model
  Ckpt --> HF["HF safetensors\nreshape_ops / weight_loader"]

  InfCfg --> Gen["生成控制\nGenerationController"]
  Gen --> VLLM["vLLM router/client/controller"]
  VLLM --> Roles
  Gen --> Eval["Eval metrics / benchmark wrappers"]
  Gen --> RL["RLVR rollout samples"]
  RL --> Trainer
```

## 3. 训练路径：Pretrain / SFT

```mermaid
sequenceDiagram
  participant E as playground Exp
  participant T as DecoderPretrainTrainer
  participant PM as ParallelManager
  participant D as DataConfig/DataLoader
  participant M as Model
  participant P as PP/FWBW Scheduler
  participant O as GradientManager/Optimizer
  participant C as Checkpointer
  participant G as GlobalMetrics/Logger

  E->>E: update_from_args() + sanity_check()
  E->>T: trainer_cfg.get_trainer_cls()(exp).train()
  T->>PM: initialize(nccl) + set_mesh(parallel_cfg)
  T->>C: set_autoresume() + load_checkpoint()
  T->>M: model_cfg.build_model() for VPP chunks
  T->>O: optimizer_cfg.build_gradient_manager(model)
  T->>D: data_cfg.build_dataloader(dp_rank, dp_size)
  T->>G: metric_cfg.register() + init_timers()

  loop train_step
    T->>D: sync_get_data()
    D-->>T: batch
    T->>P: configure(models, data, loss_fn, preprocess)
    P->>M: forward_head/chunk/tail by PP stage
    M-->>P: logits / loss output
    P-->>T: backward completed
    T->>O: grad_manager.step()
    T->>G: reduce metrics + logs
    opt checkpoint interval
      T->>C: dump_ckpt(model, optimizer, scheduler, data)
    end
  end
```

核心关系：

- `playground/.../Exp` 只组合和覆盖配置；真正运行由 `trainer_cfg.get_trainer_cls()` 返回的 trainer 完成。
- `DecoderPretrainTrainer.before_train()` 初始化分布式、日志、计时器、指标、checkpoint、model、optimizer、dataloader、scheduler。
- 每步训练通过 `model_cfg.get_pp_scheduler()` 选择 `FWBWScheduler` / `PPScheduler` / `VPPScheduler`，由 scheduler 串起数据同步、`data_cfg.preprocess()`、模型前后向和 `trainer_cfg.loss_func()`。
- `GradientManagerConfig` 根据 `use_distributed_optimizer` 构建 `Zero1GradientManager` 或 `AccInFP32GradientManager`。
- `Checkpointer` 保存 rank-specific `pt` 分片，也可通过 `hf_checkpoint.dump_safetensors()` 导出 HF safetensors。

## 4. Eval / RLVR / vLLM 生成路径

```mermaid
flowchart LR
  subgraph ExpRoles["多角色实验 entrypoint"]
    RouterRole["ROLE=router"]
    VLLMRole["ROLE=vllm/generator"]
    EvalRole["ROLE=evaluator"]
    TrainerRole["ROLE=trainer"]
  end

  RouterRole --> Router["vLLM Router\n/v1/completions proxy\nRedis 发布地址"]
  VLLMRole --> Worker["VLLMController\n启动 vllm serve\n健康检查后注册"]
  Worker --> Router

  EvalRole --> Client["VLLMClient"]
  Client --> Router
  EvalRole --> GenEval["GenableEvalConfig eval"]
  GenEval --> GC["GenerationController\n多进程 + asyncio"]
  GC --> Items["GenableItem generate"]
  Items --> Client

  TrainerRole --> PPO["PPOTrainer"]
  PPO --> Flow["FlowController\nSimple / FullyAsync"]
  Flow --> GC
  GC --> TrainItems["TrainableItem generate_for_train"]
  TrainItems --> Client
  PPO --> Pack["rollouts -> PPOSample\nPackedPPOSamples"]
  Pack --> ActorCritic["actor / critic / reference\nPackedModel"]
```

核心关系：

- Eval 文件通常用 `ROLE` 分发：`router` 启动 `VLLMRouter`，`vllm` 启动 worker，`evaluator` 等待服务后调用 `eval_cfg.eval()`。
- `GenerationController` 是通用异步生成入口：普通评测走 `GenableItem.generate()`，训练 rollout 走 `TrainableItem.generate_for_train()`。
- RLVR 的 `PPOTrainer` 管理 actor / critic / reference 三类模型，并通过 `FlowController` 决定 rollout 与训练版本的异步策略。
- `VLLMDeployConfig.deploy_training_model()` 可把训练模型导出到 hot path，并让 vLLM worker reload 权重。

## 5. 模型内部关系

```mermaid
flowchart TB
  Cfg["DecoderLLMConfig / model-specific Config\nQwen3 · Step3.5 · Step3V"] --> Map["build_layer_map\nPP × VPP layer allocation"]
  Map --> Llama["LlamaLikeModel"]
  Llama --> Head["forward_head\nInputEmbedding"]
  Llama --> Blocks["forward_chunk\nTransformerBlock list"]
  Llama --> Tail["forward_tail\nOutputEmbedding"]

  Blocks --> Norm1["RMSNorm"]
  Blocks --> Attn["GroupedQueryAttention"]
  Blocks --> Norm2["RMSNorm"]
  Blocks --> FFN["FeedForward or MoEBlock"]

  Attn --> Rope["RoPE"]
  Attn --> Core["AttentionCore\noptimizable flash-attn"]
  FFN --> Dense["MLP / SwiGLU"]
  FFN --> MoE["MoE gate + GroupedExperts"]
  MoE --> Dispatch["TokenDispatcher\nDeepEP / NPU all-to-all"]

  Llama --> PM["PM: TP/PP/CP/EP groups"]
  Head --> CP["scatter_to_balanced_cp_region when CP>1"]
  Tail --> TP["Vocab-parallel output"]
```

核心关系：

- `DecoderLLMConfig.build_model()` 默认构建 `LlamaLikeModel`；具体模型配置（如 Qwen3、Step3.5、Step3V）覆盖子配置或 `build_model()`。
- `LlamaLikeModel` 通过 `PM.rank_in("PP")` 与 `get_vpp_rank()` 只构建本 pipeline stage / virtual stage 的层。
- `MegatronModule.forward()` 抽象为 head → chunk → tail：PP 首 stage 负责 embedding，末 stage 负责 logits，中间 stage 仅处理隐藏态。
- 注意力、FFN、MoE、embedding 等通用组件位于 `steptronoss/model/common/`；可替换性能实现通过 `@optimizable(...)` 暴露。

## 6. 模块职责表

| 模块 | 主要职责 | 典型上游 | 典型下游 |
|---|---|---|---|
| `playground/` | 实验定义与模型/数据/资源配置覆盖 | 用户、启动工具 | `steptronoss.exp`、trainer entrypoint |
| `tools/` | 单机多任务启动、生成多机脚本、torchrun 包装 | 用户 CLI | `ResourceConfig.extract()`、各 ROLE 进程 |
| `steptronoss.exp` | 抽象/具体 Config、资源、checkpoint、inference、SFT/NTP/RL 配置 | `playground/` | `core.trainers`、`data`、`model`、`optimizer`、`generation` |
| `steptronoss.core` | 分布式进程组、TP/PP/CP 工具、pipeline scheduler、trainer、RL flow controller | trainer / model / optimizer | PyTorch distributed、model forward/backward |
| `steptronoss.model` | LLM/VLM 模型、Transformer block、attention/FFN/MoE/embedding/ViT、加速算子入口 | `model_cfg.build_model()` | trainer、optimizer、checkpoint、generation weight export |
| `steptronoss.data` | 数据 recipe、dataset、sampler、packing、`MixedPackedDataloader`、multimodal 数据 | `data_cfg.build_dataloader()` | trainer / scheduler / model |
| `steptronoss.optimizer` | optimizer 构建、梯度规约/裁剪、Zero1/distributed optimizer、Muon、scheduler | trainer | model parameters、metrics |
| `steptronoss.checkpointing` | rank 分片 checkpoint、auto-resume、HF safetensors、在线 reshape | trainer / vLLM deploy | model、optimizer、scheduler、dataloader |
| `steptronoss.generation` | 异步生成控制、Genable/Trainable item、vLLM router/client/controller、benchmark 协议 | eval / RL trainer | vLLM server、rollout/eval result |
| `steptronoss.tokenizer` / `text_processing` | HF tokenizer 兼容、对话文本/数学处理 | data / RL metrics / eval | dataset transform、generation prompt/result |
| `steptronoss.utils` / `timers` | 参数覆盖、日志、指标、通信工具、内存跟踪、optimizable 开关 | 几乎所有模块 | 日志/指标产物、分布式辅助、性能优化开关 |

## 7. 一句话理解

StepTronOSS 的主干是 **配置驱动的实验系统**：`playground` 写实验配置，`exp` 把配置对象连接起来，`tools` 按 `ResourceConfig` 拉起角色，`core.trainers` 在 `PM` 分布式网格上组装 `data + model + optimizer + checkpoint + metrics` 并执行训练；Eval/RLVR 则在这条主干旁接入 `generation + vLLM`，把生成结果回流为评测指标或 PPO rollout 样本。

# H200 FP8 WGMMA 累加器指令级验证报告

## 1. 结论

已按指令级方式重新验证：实验不调用 Torch、cuBLAS 或任何完整 GEMM 算子，而是通过 CuTe 的单条 WGMMA atom，直接生成：

```ptx
wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3
```

在 NVIDIA H200（SM90a）上确认：

1. WGMMA 的 `f32` accumulator 接口**不等于逐项 IEEE FP32 累加**。
2. 使用文章提供的“零乘积 + 预置 accumulator”方法确认：单条 FP8 WGMMA 会把输入 accumulator 的 FP32 尾数最低 **10 bit 直接截断为零**，不是 round-to-nearest。
3. 因而可观察 accumulator 只有 13 个显式 fraction bit（加隐含 leading 1 后为 14-bit significand）；按 `1 sign + 8 exponent + 13 fraction` 计数即常称为 **FP22 accumulator**。
4. 长 K 交叉实验中，不周期性导出 WGMMA 局部和时，本构造从等效 `K=1024` 开始出现误差。
5. 等效 `K=65536` 时，数学结果应为 `63520`，连续 WGMMA 只得到 `16398`，绝对误差 `47122`。
6. 每 4 条 WGMMA（每 128 个 K 元素）把局部和导出并用普通 `add.rn.f32` 加入独立 FP32 outer accumulator，可在等效 `K<=1,048,576` 的测试范围内得到精确结果。

因此，若要求“FP8 输入、FP32 输出”具备接近标准 FP32 求和的行为，**连续使用 Hopper WGMMA accumulator、不做周期性两级累加，不达标**。

## 2. 为什么本方法能够隔离硬件累加器

源码：`wgmma/wgmma_fp8_accum.cu`

- 操作数直接存入 shared memory 的 GMMA swizzle layout。
- 使用 `SM90_64x8x32_F32E4M3E4M3_SS_TN` atom。
- 每次 `cute::gemm(mma, ...)` 只展开成一条 `m64n8k32` FP8 WGMMA 指令。
- 没有调用 torch、cuBLAS、cuBLASLt 或 CUTLASS GEMM mainloop。
- `results/wgmma_fp8_accum.ptx` 保存了编译后的 PTX，可直接检查 WGMMA 指令。
- 同一块 E4M3 tile 被重复送入同一组 accumulator 寄存器，等价于沿 GEMM K 维串联多个相同 K=32 tile。

此外，`wgmma/wgmma_zero_add_probe.cu` 复现了文章提供的、更直接的 accumulator ingress 测试：A、B 全零，给 accumulator 预置特定位模式，只执行一条 WGMMA。数学结果必须与初始 accumulator 完全相同，因此任何 bit 改变都直接来自 WGMMA accumulator 的内部格式转换。

### 零乘积位模式实验：直接测出 10-bit 截断

文章初值 `0x404073ff`（3.007079839706421）经一条 `m64n16k32.f32.e4m3.e4m3`、且 `A×B=0` 后，在 H200 上输出 `0x40407000`（3.0068359375）。最低 10 bit `0x3ff` 被清零。

边界扫描结果：

| 输入 bits | 输出 bits |
|---|---|
| `0x40407000` | `0x40407000` |
| `0x40407001` | `0x40407000` |
| `0x404071ff` | `0x40407000` |
| `0x40407200` | `0x40407000` |
| `0x404073ff` | `0x40407000` |
| `0x40407400` | `0x40407400` |
| `0x404077ff` | `0x40407400` |

对本次扫描的正正规数，映射为 `output_bits = input_bits & 0xfffffc00`。`0x404073ff` 明明更靠近 `0x40407400`，硬件仍输出 `0x40407000`，证明是截断而非最近偶数舍入。原始数据见 `results/wgmma_zero_add_results.csv`，生成 PTX 见 `results/wgmma_zero_add_probe.ptx`。

对比两个内核模板：

### 原生连续累加

```text
WGMMA(C) -> WGMMA(C) -> ... -> C
```

等待和 commit 只处理异步流水，不以普通 FP32 ALU 指令消费 accumulator，因此不会人为提升精度。

### 每 128 K 两级累加

```text
4 × WGMMA(local)
outer = add.rn.f32(outer, local)
local = 0
```

这里 outer 是独立的通用 FP32 寄存器 fragment。这也是正确的“周期性提升”模型；不能简单把已经很大的 FP32 outer 值重新喂给 WGMMA，否则它会再次被收窄到 WGMMA accumulator 的内部格式。

## 3. 长 K 的可精确分析输入构造

每条 WGMMA 的 K 为 32：

- A 的 32 个元素均为 `1`。
- B 中 31 个元素为 `1`，1 个元素为 `1/64 = 0.015625`。
- 所有数均可被 E4M3 二进制精确表示。
- 每条 WGMMA 的精确增量为：`31 + 1/64 = 31.015625`。
- 重复 R 次后的高精度参考为：`R × 31.015625`，等效 GEMM `K=32R`。

该构造避免了随机量化误差、scale 误差和近零相对误差问题，输出差异只能来自乘加/累加路径。

## 4. H200 实测结果

| WGMMA 次数 | 等效 K | 精确参考 | 连续 WGMMA | 每 4 条导出到 FP32 | 连续累加绝对误差 | 两级累加绝对误差 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 31.015625 | 31.015625 | 31.015625 | 0 | 0 |
| 4 | 128 | 124.0625 | 124.0625 | 124.0625 | 0 | 0 |
| 8 | 256 | 248.125 | 248.125 | 248.125 | 0 | 0 |
| 32 | 1,024 | 992.5 | 992.125 | 992.5 | **0.375** | 0 |
| 128 | 4,096 | 3,970 | 3,968 | 3,970 | **2** | 0 |
| 512 | 16,384 | 15,880 | 15,872 | 15,880 | **8** | 0 |
| 2,048 | 65,536 | 63,520 | 16,398 | 63,520 | **47,122** | 0 |
| 8,192 | 262,144 | 254,080 | 16,398 | 254,080 | **237,682** | 0 |
| 32,768 | 1,048,576 | 1,016,320 | 16,398 | 1,016,320 | **999,922** | 0 |
| 131,072 | 4,194,304 | 4,065,280 | 16,398 | 4,063,760.25 | **4,048,882** | 1,519.75 |

原始结果：`results/wgmma_direct_results.csv`。

## 5. 哪些 GEMM 场景不达标

以下判断针对“期望接近 FP32 accumulator”的要求：

### 明确高风险

- FP8 E4M3 GEMM 直接沿长 K 链式使用 WGMMA accumulator。
- 没有定期把局部和导出到独立 FP32 accumulator。
- 同号部分积占主导，running sum 持续增长。
- running sum 较大，但仍需加入相对较小的低位贡献。
- K 达到数千及以上；本特定构造在 `K=1024` 已出现可观测偏差。

### 极端失败

- running sum 超出 WGMMA 内部 accumulator 可维持的有效范围。本构造在结果接近 16K 后进入平台，后续绝大多数贡献丢失。
- 这不是 E4M3 输入溢出：输入只有 `1` 和 `1/64`，都在 E4M3 范围内。
- 也不是 FP32 输出溢出：正确结果最高仅约 406 万，远小于 FP32 范围。

### 相对安全或可缓解

- K 很短，且局部和的量级、动态范围均较小。
- 每约 128 个 K 元素将 WGMMA 局部 accumulator 清零，并用独立 FP32 accumulator 合并局部和。
- 使用更小 promotion interval 可进一步降低局部误差，但会增加指令、依赖和寄存器压力。

阈值不是一个只由 K 决定的常数。部分积的符号、顺序、幅度比以及 promotion interval 都会改变失败点；`K=1024` 是本构造的实测起点，不应解释为所有数据的统一边界。

## 6. 与前一版实验的关系

前一版 `scripts/fp8_accum_repro.py` 和 `results/h200_fp8_results.jsonl` 只观察了 Torch/cuBLASLt 的最终结果，无法排除库算法选择，因此**不再作为硬件 accumulator 的主要证据**。它们保留为上层行为对照；本报告结论以 `wgmma/` 和 `wgmma_direct_results.csv` 为准。

## 7. 复现

```bash
cd h200_fp8_accumulator_precision
bash wgmma/build_and_run.sh
bash wgmma/build_and_run_zero_add.sh
```

要求：Hopper SM90a、CUDA nvcc、CUTLASS/CuTe headers。脚本只用 CUTLASS headers 提供数据类型、shared-memory layout 和 WGMMA atom，不链接或调用 CUTLASS GEMM。

## 8. 限制

- 本轮验证 E4M3×E4M3、F32 accumulator 的 `m64n8k32` WGMMA 变体。
- 重复同一 tile 是为了让参考结果可严格解析；后续可扩展到不同 tile 顺序、正负抵消和其他 N tile 形状。
- 本实验确定了“不是完整 FP32 accumulator”及其失效模式，但仅凭输出反推内部确切 mantissa/exponent 位数仍需更多边界扫描，不应把约 `16398` 的平台简单命名为某个公开格式。


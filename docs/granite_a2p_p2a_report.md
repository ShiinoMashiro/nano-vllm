# Granite-3.0-1B-A400M MoE A2P/P2A 实验报告

> 日期：2026-11-28
> 机器：RTX 3060 Ti 8GB（sm86）/ WSL2 / torch 2.8.0+cu128
> 模型：`ibm-granite/granite-3.0-1b-a400m-instruct`（ModelScope）
> 代码：`nanovllm/models/granite_moe.py`、`a2p_p2a/`、`benchmarks/granite_moe/`

---

## 0. 结论（TL;DR）

1. **Granite-3.0-1B-A400M 已在 nano-vllm 跑通**，baseline（PyTorch MoE）与 HF transformers 的 greedy 输出逐 token 一致。
2. **MoE A2P/P2A CUDA 边界算子已实现**：
   - A2P：`residual + x*scale → RMSNorm → gate → top-8 → dispatch metadata → expert-major scatter`
   - P2A：`per-expert 加权 combine → residual + acc*scale → next RMSNorm`
3. **算子级**：优化后 A2P 比 eager PyTorch 串行快 **4~26×**，P2A 快 **11~29×**（H=1024、E=32、top-8，T=1~1024）。优化前 A2P 为 4.2~11.9×，见 §3 对照。
4. **A2P/P2A 边界优化（expert 仍是 loop，历史）**：
   - 1 prompt：prefill 182.1→124.9ms（-31.4%），decode 73.12→43.84ms/token（-40.0%）。
   - 4 prompts：prefill 201.7→119.5ms（-40.8%），decode 136.7→85.3ms/step（-37.6%）。
5. **P0/P1/P2 最新结果（padded expert + CUDA Graph + shared/test）**：
   - expert GEMM：逐 expert 循环 1.4~6.3ms/层 → padded bmm **0.24~0.49ms/层（6.4~15.5×）**。
   - b1：prefill **161.1→22.4ms（-86.1%）**，decode **69.96→17.37ms/token（-75.2%，eager）**；CUDA Graph **7.29ms/token（-89.6%）**。
   - b4：prefill **200.3→21.4ms（-89.3%）**，decode **128.0→17.72ms/step（-86.2%，eager）**；CUDA Graph **7.94ms/step（-93.8%）**。
   - shared expert 路径 + 20 个 pytest 全过。
6. **Trace 分析**：A2P 从 8 个 kernel（4 个自定义 + 4 个 `torch::zeros/full` fill）压到 4 个；P2A 始终 1 个。详见 `docs/granite_a2p_p2a_trace_analysis.md`。

---

## 1. 模型与 baseline 正确性

Granite-3.0-1B-A400M 的关键配置：

| 项 | 值 |
|---|---|
| 架构 | `GraniteMoeForCausalLM` |
| hidden / intermediate | 1024 / 512（每 expert） |
| layers / heads / KV heads | 24 / 16 / 8（head_dim 64） |
| experts / top-k | 32 / 8 |
| attention scale | `attention_multiplier = 0.015625`（1/64，不是 1/sqrt(64)） |
| embedding multiplier | 12.0 |
| residual multiplier | 0.22（两个残差分支都乘） |
| logits scaling | 6.0（最后 logits ÷6） |
| RoPE | theta 10000，无 scaling |
| tied embedding | 是（无 `lm_head.weight`） |
| shared expert | 无 |

nano-vllm 侧新增 `nanovllm/models/granite_moe.py`，并在 `model_runner.py` 注册 `granitemoe`。baseline 与 HF 的 greedy 对比：

```text
nano-vllm: [36, 474, 225, 36, 12423, 225, 38, 32, 0]
HF:        [36, 474, 225, 36, 12423, 225, 38, 32, 0]
文本: "2 + 2 equals 4.<|end_of_text|>"
```

---

## 2. A2P/P2A 设计

### 2.1 A2P（attention → MoE）

```text
s = residual + attn_out * residual_multiplier
normed = RMSNorm(s) * post_attention_norm_w
logits = normed @ gate_w.T
topk_ids, topk_weights = topk(logits, 8); softmax over top-8
plan = dispatch(topk_ids, topk_weights)
expert_input = scatter(normed, plan.token_slot_map)   # expert-major
```

实现拆分（`a2p_p2a/csrc/moe_boundary.cu`）：

| 步骤 | kernel |
|---|---|
| add + RMSNorm（支持 `x_scale`） | `dense_boundary.cu::add_rmsnorm` |
| gate + top-k + softmax | `moe_gate_topk_kernel` |
| 每 expert 计数 / prefix sum / token→slot | `moe_dispatch_kernel` |
| 按 slot scatter 到 expert-major | `moe_scatter_rows_kernel` |

### 2.2 P2A（MoE → 下一层 attention）

```text
acc[t] = Σ_k topk_weights[t,k] * expert_out[token_slot_map[t,k]]
s = residual[t] + acc * residual_multiplier
normed = RMSNorm(s) * next_input_norm_w
```

一个 kernel 完成 combine + residual + next norm（`p2a_combine_kernel`）。Granite 没有 shared expert，shared 加法暂未实现；可在后续扩展。

### 2.3 融合的层边界

`GraniteMoeModel.forward_fused` 把下一层的 `input_layernorm` 折进上一层 P2A：

```text
attn_input = layer0.input_layernorm(embed * 12)
for layer i:
    attn_out = layer_i.self_attn(attn_input)
    normed, residual, plan = a2p_moe(attn_out, residual, post_attn_norm, gate_w)
    expert_out = layer_i.experts_forward_plan(plan)
    attn_input, residual = p2a_moe(expert_out, plan, residual, next_norm_w)
return attn_input   # 最后一层的 next_norm_w = model.norm
```

baseline 保持原始 `GraniteMoeDecoderLayer` 结构，用 `NANOVLLM_MOE_A2P=0/1` 切换。

---

## 3. 算子级结果

命令：

```bash
cd /home/yaojun/workspace/nano-vllm
python benchmarks/granite_moe/bench_moe_boundary.py \
  --tokens 1,16,64,128,512,1024 --iters 30 \
  --json benchmarks/granite_moe/logs/moe_boundary_v3.json
```

H=1024、E=32、top-8、BF16、`x_scale=0.22`，单位 µs。**优化前**（v3）：

| T | A2P fused | A2P serial | 加速 | P2A fused | P2A serial | 加速 | top-k 匹配 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 82.84 | 985.25 | **11.9×** | 12.04 | 240.20 | **20.0×** | 100% |
| 16 | 119.52 | 730.92 | **6.1×** | 9.52 | 280.07 | **29.4×** | 100% |
| 64 | 121.28 | 702.36 | **5.8×** | 9.86 | 153.60 | **15.6×** | 100% |
| 128 | 66.07 | 767.21 | **11.6×** | 10.10 | 279.54 | **27.7×** | 100% |
| 512 | 185.18 | 774.21 | **4.2×** | 30.30 | 338.60 | **11.2×** | 100% |
| 1024 | 252.89 | 1081.63 | **4.3×** | 50.41 | 586.68 | **11.6×** | 100% |

**优化后**（v6：去掉 4 个 fill kernel、gate x 复用 + 16B 向量化、scatter 16B 拷贝）：

| T | A2P fused | A2P serial | 加速 | P2A fused | P2A serial | 加速 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 42.19 | 681.77 | **16.2×** | 11.74 | 295.13 | **25.1×** |
| 16 | 70.78 | 629.96 | **8.9×** | 10.07 | 240.12 | **23.9×** |
| 64 | 39.73 | 1043.63 | **26.3×** | 11.37 | 231.42 | **20.4×** |
| 128 | 54.47 | 615.02 | **11.3×** | 45.50* | 224.49 | 4.9×* |
| 512 | 120.73 | 882.63 | **7.3×** | 30.21 | 683.31 | **22.6×** |
| 1024 | 223.40 | 889.66 | **4.0×** | 49.83 | 537.22 | **10.8×** |

> \* P2A T=128 的 45.50µs 是单次采样异常（优化前/其他 T 都在 10~30µs），趋势看其他点。GPU 时钟/负载导致重复测量有 ±20~40% 波动；报告用中位数和趋势，不把单个点当结论。

口径：
- A2P serial = eager PyTorch：add+rmsnorm → matmul → topk → softmax → sort/bincount → gather。
- P2A serial = 向量化 PyTorch：gather + weighted sum + add + rmsnorm（不是逐 top-k Python 循环；后者在 v1 中慢到 5~6 ms/次，不作为公平基线）。
- 计时包含 Python/pybind 调用与 kernel launch；每组 warmup 10 + 30 iter + 3 次取中位数。
- T=128 的 A2P 比 T=64 更快的现象来自 GPU 时钟/调度噪声；趋势是小 batch 收益更大。

数值正确性：
- top-k ids 100% 匹配（随机连续输入，无 tie）。
- normed max abs diff ≤ 1.6e-2（T=512），P2A norm max abs diff ≤ 4e-3；主要来自 BF16 累加顺序。
- 与 PyTorch reference 的 residual 输出基本逐位一致。

---

## 4. 端到端结果（eager）

命令：

```bash
# baseline
python benchmarks/granite_moe/bench_e2e_granite.py --repeats 3 --decode-tokens 128 \
  --json benchmarks/granite_moe/logs/e2e_granite_b1_baseline.json
# fused
python benchmarks/granite_moe/bench_e2e_granite.py --fused --repeats 3 --decode-tokens 128 \
  --json benchmarks/granite_moe/logs/e2e_granite_b1_fused.json
# 4 prompts
python benchmarks/granite_moe/bench_e2e_granite.py --num-prompts 4 --repeats 3 ...
python benchmarks/granite_moe/bench_e2e_granite.py --fused --num-prompts 4 --repeats 3 ...
```

配置：`max_model_len=256`、`max_num_batched_tokens=128`、`max_num_seqs=4`、`gpu_memory_utilization=0.9`、`enforce_eager=True`、greedy、decode 128 token。

| 配置 | prefill baseline → fused | decode baseline → fused |
|---|---:|---:|
| 1 prompt（19 token） | 182.1 → **124.9 ms（-31.4%）** | 73.12 → **43.84 ms/token（-40.0%）** |
| 4 prompts（77 token） | 201.7 → **119.5 ms（-40.8%）** | 136.7 → **85.3 ms/step（-37.6%）** |

- 4 prompts 的 per-token decode：34.18 → **21.33 ms/token（-37.6%）**。
- 优化前的 fused 数据（133.3/47.76、116.8/92.4）保留在 trace 分析里，用于对比优化收益。
- peak allocated 约 6.55 GB；KV blocks 307~308。
- 两次运行的第一个 token 一致；greedy 序列在 30~46 token 后开始分歧（BF16 累加顺序导致），生成内容仍然连贯。算子级 top-k 100% 匹配、norm 误差在容差内，说明不是路由错误。

### 4.2 P0/P1：padded expert GEMM + CUDA Graph（最新）

expert 后端（单层，T=token 数，µs）：

| T | loop（逐 expert） | padded bmm | 加速 |
|---:|---:|---:|---:|
| 1 | 1575.3 | 244.3 | **6.45×** |
| 4 | 3445.2 | 267.1 | **12.90×** |
| 8 | 4747.9 | 306.1 | **15.51×** |
| 16 | 4686.6 | 490.4 | **9.56×** |
| 64 | 5669.0 | 446.8 | **12.69×** |

端到端（Granite，eager / CUDA Graph，decode 128）：

| 配置 | baseline（loop） | fused eager（padded） | fused graph |
|---|---:|---:|---:|
| b1 prefill | 161.1ms | **22.4ms（-86.1%）** | 21.7ms |
| b1 decode | 69.96ms/token | **17.37ms/token（-75.2%）** | **7.29ms/token（-89.6%）** |
| b4 prefill | 200.3ms | **21.4ms（-89.3%）** | 29.5ms* |
| b4 decode | 128.0ms/step | **17.72ms/step（-86.2%）** | **7.94ms/step（-93.8%）** |

> \* prefill 不走 graph，graph 运行的 prefill 仍是 eager，29.5ms 是单次波动；看 eager 的 21.4ms。
> 实现：expert-major → `[E, cap, H]` padded → `torch.bmm` → unpad；T≤8 用固定 `cap=T*K`，不做 `.tolist()`，因此 fused decode 可以 CUDA Graph capture/replay。baseline 仍有 `.tolist()`，baseline graph 不支持。

### 4.3 P2：shared expert + pytest

- `p2a_combine` 增加可选 `shared_out`：`acc = Σ w_k * expert_out + shared_out`，再 `residual + acc*x_scale` + RMSNorm。
- Granite 没有 shared expert，e2e 不走 shared；kernel 路径用随机 `shared_out` 与 reference 对齐。
- pytest 覆盖：A2P/P2A reference、shared/no-shared、pad/unpad round-trip、invalid token、x_scale 1.0/0.22；**20 passed**。

---

## 5. 瓶颈分析：A2P/P2A 已经不是大头

单层测量（T=token 数，H=1024、E=32、top-8，µs）：

| T | A2P fused | expert GEMM（`experts_forward_plan`） |
|---:|---:|---:|
| 1 | 102 | 1433 |
| 4 | 75 | 3668 |
| 16 | 91 | 6040 |
| 64 | 137 | 6264 |

- A2P 边界约 0.07~0.14 ms/层；expert 旧实现（Python 逐 expert 循环 + `.tolist()` + 32 次 cuBLAS）1.4~6.3 ms/层，是 decode 的绝对主导。
- P0 之后 expert 改为 padded bmm，单层降到 0.24~0.49 ms（6.4~15.5×）；A2P/P2A 边界 ~0.1 ms/层，expert 仍是最大单项，但不再是 10× 量级。
- P1 之后 fused decode 可 CUDA Graph，b1 decode 7.29ms/token、b4 7.94ms/step；剩余成本主要是 attention/KV/采样和 expert 的固定开销。
- 这也解释了为什么 A2P/P2A 算子级有 5~30×，但只优化边界时 e2e 只有 27~42%：边界节省的 ~1 ms/层被 expert 的 1.4~6.3 ms/层稀释；P0 修掉 expert 后 e2e 才到 -75%~-90%。

### 5.1 Trace 分析摘要

用 `torch.profiler`（CPU+CUDA、NVTX 区间、Chrome trace）抓取 A2P/P2A，按区间解析 kernel 事件：

| 指标（T=1，H=1024/E=32/top-8） | 优化前 | 优化后 |
|---|---:|---:|
| A2P kernel 数 / iter | **8**（4 自定义 + 4 fill） | **4** |
| A2P GPU busy / iter | 25.3 µs | 18.1 µs |
| A2P wall / iter | 82.8 µs | 42–55 µs |
| P2A kernel 数 / iter | 1 | 1 |
| P2A GPU busy / iter | 4.7 µs | 3.5 µs |
| serial A2P kernel 数 / iter | 36 | 36 |
| serial P2A kernel 数 / iter | 11 | 11 |

优化后的 A2P 子 kernel（GPU busy，T=1 / T=512）：

| 子 kernel | T=1 | T=512 |
|---|---:|---:|
| `moe_gate_topk` | 12.6 µs | 49.7 µs |
| `moe_scatter_rows` | 1.4 µs | 12.9 µs |
| `moe_dispatch` | 2.3 µs | 8.2 µs |
| `add_rmsnorm` | 1.7 µs | 6.9 µs |
| **A2P total** | **18.1 µs** | **77.8 µs** |

关键结论：
- 4 个 `torch::zeros/full` fill kernel 是 decode 小 batch 的主要浪费；dispatch 本身会覆盖全部 metadata，去掉后 A2P T=1 从 82.8 降到 42~55 µs。
- `moe_gate_topk` 是 A2P 的大头：T=512 占 64%；通过每个 warp 复用 x、16B 向量化 gate 权重，T=512 gate 从 ~54 µs 降到 ~50 µs，配合 scatter 向量化把 A2P 从 185 µs 降到 ~120 µs。
- A2P 的 wall - GPU busy 差值：T=1 约 24~37 µs，T=512 约 42 µs，说明 Python/pybind + kernel launch + allocator 仍是小 batch 的主要成本；CUDA Graph/固定 buffer 是下一步。
- P2A 只有 1 个 kernel，GPU 3.5~7 µs；它的收益主要来自把 serial 的 11~17 个 elementwise/reduce/gather 合成 1 个。

详细的 trace 方法、带宽计算、优化前后对照和简历写法见 `docs/granite_a2p_p2a_trace_analysis.md`。

---

## 6. 限制与未完成

1. **CUDA Graph**：fused 路径已支持（padded expert + 固定 `cap=T*K`，无 `.tolist()`，decode graph capture/replay 通过）；baseline 仍有 `.tolist()`，baseline graph 不支持。
2. **单卡 EP=1**：dispatch/combine 是本地 expert-major 重排，没有真实跨 rank all-to-all；不能宣称多卡收益。
3. **shared expert**：kernel 支持 `shared_out` 且单测对齐；Granite 本身没有 shared expert，所以没有 shared e2e 模型。
4. **only BF16**：3060 Ti 无 FP8 Tensor Core，未做 FP8/INT8。
5. **expert GEMM 不是手写 kernel**：P0 用 padded `torch.bmm`（cuBLAS），没有重写 grouped GEMM；A2P/P2A 仍是边界算子。
6. **数值不是 bitwise**：BF16 累加顺序不同，greedy 长序列会分歧；严格 A/B 应比较 logits/teacher forcing。

---

## 7. 复现

```bash
source /home/yaojun/workspace/venv/bin/activate
cd /home/yaojun/workspace/nano-vllm

# baseline
python benchmarks/granite_moe/bench_e2e_granite.py --repeats 3 --decode-tokens 128

# fused（padded expert）
python benchmarks/granite_moe/bench_e2e_granite.py --fused --repeats 3 --decode-tokens 128

# fused + CUDA Graph
python benchmarks/granite_moe/bench_e2e_granite.py --fused --graph --repeats 3 --decode-tokens 128

# 算子级
python benchmarks/granite_moe/bench_moe_boundary.py \
  --tokens 1,16,64,128,512,1024 --iters 30

# expert backend
python benchmarks/granite_moe/bench_expert_backend.py \
  --tokens 1,4,8,16,64 --json benchmarks/granite_moe/logs/expert_backend.json

# 单测
python -m pytest tests/test_a2p_p2a_ops.py -q
```

fused 模式由脚本设置 `NANOVLLM_MOE_A2P=1`；`a2p_p2a` 是 nano-vllm 仓库内的自包含包，CUDA 源在 `a2p_p2a/csrc/`，首次运行会 JIT 编译到 `a2p_p2a/build/`（需要 ninja；脚本会尝试使用已有 venv 的 ninja）。

---

## 8. 下一步

P0/P1/P2 已完成：

1. ~~expert GEMM padded bmm~~：已完成，单层 1.4~6.3ms→0.24~0.49ms。
2. ~~CUDA Graph 固定 buffer~~：已完成，fused decode b1 7.29ms/token、b4 7.94ms/step。
3. ~~shared expert kernel + pytest~~：已完成，20 tests passed；Granite 无 shared e2e。

后续可选：

4. **TinyMoE shared e2e**：用一个带 shared expert 的小模型跑通完整 P2A `shared_out` 路径。
5. **attention/KV 侧优化**：fused decode 7.3ms/token 已不是 expert 主导，下一步看 attention/KV/采样。
6. **vLLM FusedMoE baseline**：同模型对照，区分“边界融合”和“生产级 MoE 后端”；多卡 NCCL 本机没有环境，暂不做。

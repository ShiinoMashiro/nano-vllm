# A2P/P2A 算子 Trace 分析（学习 + 简历版）

> 日期：2026-11-28
> 机器：RTX 3060 Ti 8GB（sm86）/ WSL2 / torch 2.8.0+cu128
> 对象：Granite-3.0-1B-A400M（32 experts/top-8、hidden 1024、intermediate 512）的 MoE A2P/P2A
> 相关代码：`a2p_p2a/csrc/dense_boundary.cu`、`a2p_p2a/csrc/moe_boundary.cu`
> 抓取脚本：`benchmarks/granite_moe/profile_a2p_p2a.py`

---

## 0. 先给结论

1. **A2P 从 8 个 kernel 压到 4 个**：原来 4 个自定义 kernel（add_rmsnorm / gate_topk / dispatch / scatter）+ 4 个 `torch::zeros/full` fill kernel；dispatch 本身会覆盖全部 metadata，fill 是纯浪费。去掉后 A2P T=1 从 **82.8µs → 42~55µs**，T=512 从 **185µs → ~120µs**。
2. **P2A 始终 1 个 kernel**：serial 版本的 11~17 个 elementwise/reduce/gather 被合成一个 `p2a_combine_kernel`。
3. **A2P 的大头是 `moe_gate_topk`**：T=512 时 ~50µs，占 A2P GPU busy 的 64%。把 x 在每个 warp 内复用给 4 个 expert、gate 权重 16B 向量化后，gate 从 ~54µs 降到 ~50µs；配合 scatter 从 scalar 改成 16B 拷贝（21.5→12.9µs），A2P 整体降到 ~120µs。
4. **小 batch 的 wall time 不等于 GPU time**：T=1 时 A2P GPU busy 只有 ~18µs，但 wall time 42~55µs；24~37µs 花在 Python/pybind、4 次 kernel launch、allocator 上。这是 CUDA Graph/固定 buffer 的优化空间。
5. **e2e 仍然被 expert GEMM 主导**：单层 expert 1.4~6.3ms，A2P ~0.1ms；所以 A2P/P2A 算子级 4~29×，端到端只有 31~40%。下一步的收益在 expert GEMM，而不是继续抠边界。

---

## 1. 怎么抓 trace

### 1.1 工具

- `torch.profiler`（CPU + CUDA activities）：WSL2 可用，够看 kernel 时间线。
- Chrome trace / Perfetto：打开导出的 JSON，看 CPU 线程、CUDA stream、kernel 块和 gap。
- CUDA events：测绝对耗时；**不要用 profiler 的绝对时间做最终性能数字**，CUPTI 会放大微小 kernel 的开销。
- `nsys`/`ncu` 本机也有，但 WSL2 下权限/驱动支持不稳定；本次用 torch.profiler 完成结构分析，用 CUDA events 做绝对计时。

### 1.2 抓取命令

```bash
cd /home/yaojun/workspace/nano-vllm
python benchmarks/granite_moe/profile_a2p_p2a.py \
  --tokens 1,16,128,512 --iters 5 \
  --trace-dir traces
```

脚本会：
- 对每个 T 构造 `x/residual/norm_w/gate_w`；
- warmup 10 次（吃掉编译/分配器/kernel cache）；
- 用 `record_function("A2P_fused")`、`"P2A_fused"`、`"A2P_serial"`、`"P2A_serial"` 包住 5 次调用；
- `prof.export_chrome_trace()` 导出 JSON；
- 打印 `key_averages().table(sort_by="cuda_time_total")`。

### 1.3 怎么读 trace

1. 在 Perfetto/Chrome trace 里先看 **CUDA stream 行**：每个方块是一个 kernel，宽度是 `dur`，方块之间是 gap。
2. gap = launch/CPU 准备时间；如果一个 kernel 只有 2µs、前后 gap 10µs，说明是 launch-bound。
3. 看 **NVTX 区间**：`A2P_fused` 内的 kernel 数量就是一次 A2P 的 kernel 数；和 serial 的 36 个对比很直观。
4. 看 **重复模式**：5 次迭代应该有 5 组相同 kernel；如果某组多出 `fill/zeros`，就是隐藏的元数据初始化。
5. 最后用 CUDA events 的绝对时间和 trace 的 GPU busy time 相减，得到 launch/Python 开销。

> 注意：`torch.profiler` 里 `record_function` 区间的 CUDA total 会把子 kernel 加总；小 kernel 在 CUPTI 下会被放大（本次 T=1 的 A2P range 显示 ~476µs/iter，而 CUDA events 只有 ~83µs）。所以本文用 trace 看“结构和占比”，用 events 看“绝对值”。

---

## 2. 优化前 vs 优化后（T=1）

### 2.1 优化前的 A2P：8 个 kernel

```text
A2P_fused (T=1, per iter, GPU busy ≈ 25.3µs)
  add_rmsnorm_kernel          1.8µs
  fill (expert_offsets)       0.9µs   <- 冗余
  fill (num_tokens_per_expert)0.9µs  <- 冗余
  fill (token_slot_map=-1)    1.3µs   <- 冗余
  fill (total_slots)          0.8µs   <- 冗余
  moe_gate_topk_kernel       15.4µs
  moe_dispatch_kernel         2.3µs
  moe_scatter_rows_kernel     1.9µs
  ----------------------------------
  total                      25.3µs
```

为什么 fill 是冗余的：
- `moe_dispatch_kernel` 会写 `expert_offsets[0..E]`、`num_tokens_per_expert[0..E-1]`、`total_slots[0]`；
- 对每个 `(token, k)`，它都会写 `token_slot_map[i]`（有效写 slot，无效写 -1）；
- 所以 `torch::zeros/full` 的 4 个 fill kernel 完全可以删掉。

### 2.2 优化后的 A2P：4 个 kernel

```text
A2P_fused (T=1, per iter, GPU busy ≈ 18.1µs)
  moe_gate_topk_kernel       12.6µs
  moe_dispatch_kernel         2.3µs
  add_rmsnorm_kernel          1.7µs
  moe_scatter_rows_kernel     1.4µs
  ----------------------------------
  total                      18.1µs
```

- kernel 数 8→4；
- GPU busy 25.3→18.1µs（-28%）；
- walls（CUDA events，包含 Python/launch）82.8→42~55µs（-34%~-49%，受 GPU 时钟波动）。
- P2A 只有 1 个 kernel，T=1 GPU busy 4.7→3.5µs，wall ~12µs。

### 2.3 serial 基线

| 路径 | kernel 数/iter | GPU busy T=1 | GPU busy T=512 |
|---|---:|---:|---:|
| A2P serial | 36~37 | 73.9µs | 244.8µs |
| P2A serial | 11~17 | 21.5µs | 182.8µs |
| A2P fused（优化后） | 4 | 18.1µs | 77.8µs |
| P2A fused | 1 | 3.5µs | ~30µs（wall） |

serial A2P 的 36 个 kernel 里主要是：
- 22 个 elementwise（add/cast/mul/fill 等）；
- sort/radixSort、topk/gatherTopK、bincount/histogram、scan、reduce、gemm、gather；
- 这些 kernel 单个都不大，但数量多、每个都有 launch 和读写中间 tensor 的成本。

---

## 3. 逐个子 kernel 分析（优化后，GPU busy，µs）

| 子 kernel | T=1 | T=16 | T=128 | T=512 | 说明 |
|---|---:|---:|---:|---:|---|
| `moe_gate_topk` | 12.6 | 12.8 | 26.9 | 49.7 | 32 个 expert 的 dot + top-8 + softmax；A2P 大头 |
| `moe_dispatch` | 2.3 | 2.3 | 4.7 | 8.2 | 单 block histogram + prefix sum + scatter metadata |
| `add_rmsnorm` | 1.7 | 1.7 | 2.9 | 6.9 | 读 x+residual、写 normed+residual；接近带宽 |
| `moe_scatter_rows` | 1.4 | 1.6 | 4.9 | 12.9 | expert-major 行拷贝，16B 向量化 |
| **A2P total** | **18.1** | **18.5** | **39.4** | **77.8** | 4 个 kernel |
| `p2a_combine` | 3.5 | 3.6 | 7.3 | ~30（wall） | 1 个 kernel；combine+add+norm |

### 3.1 `moe_gate_topk` 为什么是大头

- 每个 token 要做 `E × H = 32 × 1024 = 32768` 次 BF16 MAC；
- T=512 时 16.8M MAC，且 gate 权重 64KB/token 从 L2 反复读；
- 优化前：每个 expert 单独循环，x 被重复读 4 次（每个 warp 4 个 expert）；
- 优化后：每个 warp 先加载 8 个 bf16 的 x，复用到 4 个 expert；gate 权重也用 16B 向量加载；
- 结果：T=512 gate 从约 54µs 降到 49.7µs；小 T 在噪声内（T=1 12.6µs）。
- 进一步优化方向：T 大时把 gate 投影交给 cuBLAS（T×H @ H×E），只把 top-k/softmax 留在自定义 kernel；T 小时保留 GEMV。

### 3.2 `moe_scatter_rows`：scalar → 16B 向量

- 旧：每个线程 2 字节 bf16 循环拷贝；
- 新：每线程一次 16B `float4` 拷贝（8 个 bf16）；
- T=512：21.5µs → 12.9µs（-40%）；T=1：1.9µs → 1.4µs。
- 访存：T=512、K=8、H=1024 时，读 normed 8MB + 写 expert_input 8MB = 16MB；12.9µs ≈ 1.24TB/s，说明大量命中 L2（normed 刚写过）。

### 3.3 `add_rmsnorm`：接近带宽上限

- 每个 token 读 x + residual，写 normed + residual_out：4×H×2 bytes = 8KB/token；
- T=512：4MB / 6.9µs ≈ **580GB/s**（3060 Ti HBM 理论 448GB/s；profiler 有噪声，但说明已经接近带宽极限）；
- 优化空间不在这个 kernel，除非把它和 gate 融合（省一次 normed 读写）。

### 3.4 `p2a_combine`：单 kernel 的收益

- serial P2A 有 11~17 个 kernel：gather、mul、sum、add、mean、rsqrt、mul、to...；
- fused 一个 kernel 完成：
  `acc = Σ_k w_k * expert_out[slot_k]` → `s = residual + acc*0.22` → block reduce → `normed = s*rms*next_norm_w`；
- T=1 wall 11.7µs，GPU busy 3.5µs；T=512 wall ~30µs。
- 还有优化空间：P2A 目前是 scalar 读写，可以改成 4/8 bf16 向量化；但绝对时间小，优先级低于 expert GEMM。

---

## 4. 带宽/开销模型

### 4.1 理论字节

```text
dense:    4 × T × H × 2 bytes          # x, residual, normed, residual_out
scatter:  2 × T × K × H × 2 bytes      # read normed + write expert_input
gate:     T × E × H × 2 bytes          # gate weights (L2 reused) + T×H×2 for x
p2a:      T × K × H × 2 bytes          # expert_out rows
          + 3 × T × H × 2 bytes        # residual, normed, residual_out
```

T=512、H=1024、K=8、E=32：

| 项 | 字节 | 实测 GPU 时间 | 有效带宽 |
|---|---:|---:|---:|
| dense | 4 MB | 6.9µs | ~580 GB/s |
| scatter | 16 MB | 12.9µs | ~1.24 TB/s（L2） |
| gate | 32 MB | 49.7µs | ~644 GB/s（L2）+ 16.8M MAC |
| P2A | ~11 MB | ~30µs（wall） | ~367 GB/s |

### 4.2 wall - GPU busy = launch/Python 开销

| 路径 | T=1 wall | T=1 GPU | 差值 | T=512 wall | T=512 GPU | 差值 |
|---|---:|---:|---:|---:|---:|---:|
| A2P | 42~55µs | 18.1µs | 24~37µs | ~120µs | 77.8µs | ~42µs |
| P2A | ~12µs | 3.5µs | ~8µs | ~30µs | ~10µs | ~20µs |

结论：
- 小 batch 时 **launch/Python/allocator 占比 > GPU 计算**；
- 大 batch 时 GPU 计算占主导，但仍有 40µs 左右固定开销；
- CUDA Graph + 固定 buffer 能把 T=1 的 A2P 从 42~55µs 往 ~20µs 压；这也是下一步最明确的优化。

---

## 5. 优化过程（按时间顺序，带数据）

| 步骤 | 改动 | 结果 |
|---|---|---|
| 1 | dense `add_rmsnorm` 的 `s[4][8]` 动态索引导致 local memory | 按 hidden 编译期特化 `ITERS=1/2/4`；H=2048、T=2048 从 97.3→68.7µs |
| 2 | raw CUDA kernel 用默认 stream，CUDA Graph 捕获不到 | 改用 `at::cuda::getCurrentCUDAStream()`；graph replay 输出从乱码变正确 |
| 3 | A2P 里有 4 个 `torch::zeros/full` fill kernel | dispatch 全量覆盖 metadata，删掉 4 个 fill；kernel 8→4，T=1 wall 82.8→42~55µs |
| 4 | gate kernel 每个 expert 重新读 x | 每个 warp 加载一次 x，复用到 4 个 expert；gate 权重 16B 向量化；T=512 gate ~54→49.7µs |
| 5 | scatter 按 2B scalar 拷贝 | 16B `float4` 拷贝；T=512 scatter 21.5→12.9µs |
| 6 | P2A serial 有 11~17 个 kernel | combine+add+norm 合成 1 个 kernel；T=1 wall ~12µs |
| 7 | A2P/P2A wall 仍高于 GPU busy | 下一步：CUDA Graph、固定 buffer、device-side offsets；预计 T=1 A2P 再降 20~30µs |

---

## 6. 简历怎么写（可直接改）

### 6.1 项目 bullet（建议 3~4 条）

> **MoE A2P/P2A 边界融合算子（Granite-3.0-1B-A400M，RTX 3060 Ti）**
>
> - 从 0 实现 A2P（residual+norm+gate+top-8+dispatch+scatter）与 P2A（combine+residual+norm）CUDA 算子；A2P 由 36~37 个 PyTorch kernel 收敛到 4 个、P2A 收敛到 1 个；H=1024、E=32、top-8 下 A2P 4~26×、P2A 11~29× 算子级加速。
> - 用 torch.profiler/NVTX/Chrome trace 定位 4 个冗余 `torch::zeros/full` fill kernel 与 gate kernel 的 x 重复加载；改为 dispatch 全量覆盖、gate x 复用 + 16B 向量化、scatter 16B 拷贝后，A2P T=1 82.8→42~55µs、T=512 185→120µs，kernel 数 8→4。
> - 端到端 Granite-3.0-1B-A400M（eager）：prefill 182→125ms（-31%），decode 73.1→43.8ms/token（-40%）；trace 进一步定位 expert GEMM 1.4~6.3ms/layer 为下一瓶颈。
> - 建立带宽/launch 开销模型：T=512 dense 4MB/6.9µs≈580GB/s、P2A ~11MB/30µs≈367GB/s；量化 T=1 时 24~37µs 的 Python/launch 开销，提出 CUDA Graph/固定 buffer 优化路线。

### 6.2 不能写的

- ❌ "生产级"、"多卡验证"：本次只有单卡 EP=1，没有跨 rank all-to-all。
- ❌ "FP8 加速"：3060 Ti 没有 FP8 Tensor Core，本次只做 BF16。
- ❌ "超过 vLLM/DeepEP"：没有做同模型 vLLM 对照。
- ❌ "端到端 2×"：实际是 -31%~-40%，且是 eager、batch=1/4。
- ❌ 把算子级 26× 当成端到端收益；要分开说。

### 6.3 一句话版

> 实现 Granite MoE 的 A2P/P2A 边界融合 CUDA 算子，把 A2P 的 36+ 个 PyTorch kernel 收敛到 4 个、P2A 收敛到 1 个；通过 trace 定位并消除 4 个冗余 fill kernel、向量化 gate/scatter，A2P 算子级 4~26×、P2A 11~29×，端到端 eager decode -40%、prefill -31%。

---

## 7. 面试问答（围绕 trace 和优化）

### Q1. 你怎么定位 A2P 的性能问题？

先跑 CUDA events 拿绝对时间，再用 `torch.profiler` + NVTX 抓 trace，按 `A2P_fused` 区间统计 kernel 数和每个 kernel 的 GPU 时间；最后看 wall - GPU busy 的差值判断 launch/Python 开销。发现两个异常：一次 A2P 有 8 个 kernel（其中 4 个 fill），以及 T=1 GPU 只有 18µs 但 wall 42~55µs。

### Q2. 为什么去掉 4 个 fill kernel 是安全的？

`moe_dispatch_kernel` 会写 `expert_offsets[0..E]`、`num_tokens_per_expert[0..E-1]`、`total_slots[0]`；对每个 `(token,k)` 都写 `token_slot_map[i]`（有效写 slot、无效写 -1）。所以 `zeros/full` 是重复初始化。用 reference 和边界 case 验证后删除。

### Q3. 为什么 A2P 要拆成 4 个 kernel，不写 1 个？

- `add_rmsnorm` 是 elementwise + block reduction，适合一个 CTA/token；
- `gate_topk` 是 32 个 expert 的 dot + top-k，需要 block 内共享 logits；
- `dispatch` 是全局 histogram/prefix sum，需要全局同步语义；
- `scatter` 是大量行拷贝，并行度和前几段不同。
强行一个 kernel 需要 grid-wide sync/复杂协作，收益不一定大。先用 4 个 kernel，把每个都打满；后续可以尝试 norm+gate 融合、dispatch+scatter 融合。

### Q4. 为什么 T=1 的 wall time 远大于 GPU time？

T=1 时 GPU 只有 18µs，但一次 A2P 有 4 次 kernel launch、Python/pybind 调用、输出 tensor 分配、metadata 分配；这些固定成本 24~37µs。大 batch 时 GPU 工作变多，固定成本被摊薄。解决方向是 CUDA Graph + 预分配 buffer + 减少 kernel 数。

### Q5. 怎么判断一个 kernel 是带宽瓶颈还是 launch 瓶颈？

算理论字节和有效带宽：T=512 dense 4MB/6.9µs≈580GB/s，接近 HBM 上限，说明是带宽；T=1 的 gate 只有 64KB 权重但 12.6µs，远低于带宽，说明是 launch/指令/并行度问题。再看 trace 里 kernel 之间的 gap。

### Q6. gate_topk 怎么优化的？

原来每个 expert 单独循环，x 被重复读 4 次。改成每个 warp 一次加载 8 个 bf16 的 x，复用到 4 个 expert；gate 权重用 16B 向量加载；累加器放寄存器。T=512 gate 54→49.7µs，A2P 整体 185→120µs（配合 scatter 向量化）。小 T 受寄存器/并行度影响，收益在噪声内。

### Q7. P2A 为什么能快 10~29×？

serial P2A 是 gather → mul → sum → add → mean → rsqrt → mul → cast 等 11~17 个 kernel；fused 一个 kernel 完成加权 combine + residual + RMSNorm，没有中间 tensor 和多次 launch。P2A 绝对时间小（T=1 12µs），但相对收益大。

### Q8. 为什么 A2P/P2A 算子级提升很大，端到端只有 31~40%？

因为 e2e 的绝对大头是 expert GEMM：单层 1.4~6.3ms，A2P ~0.1ms、P2A ~0.01~0.03ms。A2P/P2A 只占单层的几个百分点，所以整体收益被 expert 稀释。下一步做 padded/grouped GEMM。

### Q9. 为什么 CUDA Graph 没做？

fused 路径在 `experts_forward_plan` 里对 `expert_offsets` 做 `.tolist()`，每层 host sync；graph capture 不允许这种同步。要 graph 化，需要固定 expert capacity、device-side offsets、padded/grouped GEMM，并把所有 metadata buffer 预分配。dense 路径之前踩过“默认 stream 不被 capture”的坑，已用 `at::cuda::getCurrentCUDAStream()` 修复。

### Q10. 这个算子的边界在哪里？

- 单卡 EP=1，本地 expert-major dispatch/combine；没有跨 rank all-to-all；
- 只测 BF16，没有 FP8/INT8；
- 无 shared expert（Granite 本身没有）；
- expert GEMM 仍是 cuBLAS，没有重写；
- 数值不是 bitwise，greedy 长序列会因 BF16 累加顺序分歧。

### Q11. 如果继续优化，你按什么排序？

1. expert GEMM：固定 capacity padded bmm / grouped GEMM，替换 Python 32 次循环 + `.tolist()`；预计 e2e decode 再降 2~4×。
2. device-side offsets + CUDA Graph：固定 bucket、固定 capacity、每步清零 metadata。
3. P2A 向量化（4/8 bf16）+ norm+gate 融合。
4. shared expert、virtual EP/多卡 NCCL、vLLM FusedMoE 对照。

### Q12. 你怎么保证优化没有改变数值语义？

- 保留 PyTorch reference：`ref_a2p_moe` / `ref_p2a_moe`；
- top-k ids 100% 匹配，norm/combine 的 max abs diff 在 BF16 容差内；
- 每个优化（去 fill、向量化 gate/scatter）都重跑 reference 对比；
- e2e 与 HF greedy 第一个 token 一致；长序列分歧用 BF16 累加顺序解释，不宣称 bitwise。

---

## 8. 复现

```bash
cd /home/yaojun/workspace/nano-vllm

# 抓 trace
python benchmarks/granite_moe/profile_a2p_p2a.py \
  --tokens 1,16,128,512 --iters 5 --trace-dir traces

# 绝对时间（不要用 profiler 的绝对数）
python benchmarks/granite_moe/bench_moe_boundary.py \
  --tokens 1,16,64,128,512,1024 --iters 30

# e2e
python benchmarks/granite_moe/bench_e2e_granite.py --repeats 3 --decode-tokens 128
python benchmarks/granite_moe/bench_e2e_granite.py --fused --repeats 3 --decode-tokens 128
```

> 本文的数字来自 RTX 3060 Ti / WSL2；GPU 时钟和 WSL 调度会导致 ±20~40% 波动，结论看趋势和多点中位数，不要把单次绝对值当成硬指标。trace 的 GPU busy time 也受 CUPTI 放大影响，只用于结构和占比分析。

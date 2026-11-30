# Qwen3-1.7B A/P 融合算子：实现、调优与结论

> 日期：2026-11-30
> 机器：单卡 RTX 3060 Ti 8GB（sm86），torch 2.8.0+cu128，BF16
> 模型：`/home/yaojun/huggingface/Qwen3-1.7B`（28 层，hidden 2048，intermediate 6144，16 Q heads / 8 KV heads，head_dim 128，q/k RMSNorm + RoPE）
> 代码：`nano-vllm/a2p_p2a/{a_p_ops.py,csrc/a_p_fusion.cu}`，Qwen 接入在 `nanovllm/models/qwen3.py`
> 数据：`nano-vllm/benchmarks/qwen_a_p/logs/`

---

## 0. 一句话结论

这次把 A 和 P 都做出来了，但两者的收益来源完全不同：

1. **A 值得保留**：`q/k RMSNorm + RoPE` 合成一个原地 kernel，Qwen greedy 输出与 baseline 完全一致；CUDA Graph 下 prefill 37.50 → 23.55 ms（**1.59×，-37%**），decode 9.339 → 9.257 ms（约 **+0.9%**）。收益主要不在 decode 的 GPU 算力，而在 **prefill 仍走 eager**：baseline 每层有 q_norm / k_norm / RoPE 的多个 Python + Triton 调用，A 把它们压成一个 kernel。
2. **P 不值得默认开启**：`silu_mul` 自定义 kernel 的 GPU 时间和 torch.compile 的 `SiluAndMul` 基本一样，P 的端到端基本中性（graph decode 9.339 → 9.467 ms，约 -1.4%；eager decode 略快 2%）。原因是 Qwen 的 P 被 75 MB 的 GEMM 权重主导，activation 只有 12 KB（T=1）到 456 KB（T=38），不是融合能省的主通路。
3. **不建议把 P 写成单体 kernel**：gate/up GEMM、SiLU*up、down GEMM 之间没有可省的 HBM 主通路；强行 monolith 只会把 cuBLAS 的 GEMM 换掉，风险大于收益。P 的 epilogue 融合保留为实验开关，默认关闭。

---

## 1. 实现范围

### 1.1 A：`qk_norm_rope`

逻辑：

```text
qkv = qkv_proj(x)                         # cuBLAS
q, k, v = qkv.split(...)
qk_norm_rope(q, k, q_norm.w, k_norm.w, cos_sin_cache, positions, eps)
  = 每个 head 的 RMSNorm(q) -> RMSNorm(k) -> RoPE(q) -> RoPE(k)
o = flash_attn(q, k, v)                   # 复用 FlashAttention
out = o_proj(o)                           # cuBLAS
```

kernel 设计：

- 一个 warp 处理一个 head，`grid.y = token`，`grid.x = ceil((Hq + Hk) / WARPS)`；
- q/k 是 QKV 输出的切片，**token stride = 4096**，不是 `heads * head_dim`；kernel 显式接收 `q.stride(0)` / `k.stride(0)`，原地改写，不做 `.contiguous()`；
- 每 lane 负责 `head_dim/32` 个连续元素（128 → 4 个 bf16，8B load/store）；
- warp 内 reduce sum of squares，再广播到所有 lane；
- RoPE 的配对元素在 `lane ^ 16`，用一次 `__shfl_xor_sync` 交换；
- cos/sin cache 是 fp32，按 position 直接读；
- 为和 baseline 的 bf16 舍入顺序一致，norm 后先 round 到 bf16，再乘 weight、再 round 到 bf16，最后 RoPE；
- 使用当前 CUDA stream，原地写、无新分配，可被 CUDA Graph 捕获。

### 1.2 P：`silu_mul` 组合算子

```text
gate_up = gate_up_proj(x)      # cuBLAS
h = silu_mul(gate_up)          # 自定义 CUDA kernel: silu(gate) * up
out = down_proj(h)             # cuBLAS
```

- `silu_mul` 按 8 个 bf16（16B）向量化读写；
- `grid.y = token`，`grid.x` 覆盖 `intermediate/8` 个向量，避免每个元素做整数除法/取模；
- 这是**组合式 P**，不是单体 MLP；GEMM 仍交给 cuBLAS。

### 1.3 开关

```bash
# A：Qwen 的 q/k norm + RoPE 走自定义 kernel
NANOVLLM_A_FUSED=1

# P：MLP 的 activation 走自定义 silu_mul
NANOVLLM_P_FUSED=1

# A 的并行粒度：每个 block 1/2/4/8 个 warp（默认 4）
A2P_A_WARPS=4
```

三个开关默认都是关闭，baseline 路径不受影响。

---

## 2. 调优过程与证据

### 2.1 基线

命令：

```bash
cd nano-vllm
PATH=/home/yaojun/workspace/venv-vllm/bin:$PATH \
  ../venv/bin/python benchmarks/qwen_a_p/bench_e2e_qwen.py \
  --mode baseline --graph --num-prompts 2 --decode-tokens 64 \
  --repeats 5 --max-model-len 256 --gpu-mem 0.8
```

基线数据（graph，2 prompts，38 prompt tokens，64 decode，5 次中位数）：

| 指标 | baseline |
|---|---:|
| prefill | 37.50 ms |
| decode step（2 prompts 合计） | 9.339 ms |
| decode / token | 4.669 ms |

### 2.2 A v1：先按“连续 q/k”写，接入 Qwen 时失败

第一版假设 `q/k` 是 `[T, heads, D]` 连续张量，直接原地写。跑 Qwen 时立即报：

```text
RuntimeError: q/k must be contiguous
```

原因：`qkv.split` 出来的 q/k 形状是 `[T, H, D]`，但 token 维 stride 是 `qkv` 的总宽度 `(16+8+8)*128 = 4096`，不是 `H*D`；`q.is_contiguous()` 为 False。

处理：

- 不调用 `.contiguous()`。那会多两次 copy、多两个中间 tensor，正好吃掉融合收益；
- kernel 增加 `q_token_stride` / `k_token_stride`，只要求 head 内连续（`stride(1)=D, stride(2)=1`）；
- 用 `qkv[:, :Hq*D].view(T,Hq,D)` 这种真实切片做单测，A 结果与 eager reference 一致；
- greedy token 与 baseline 完全一致。

这一步的教训：**融合算子的接口必须接受真实框架里的 stride/layout，不能默认 contiguous**。

### 2.3 A v2：并行粒度 1/2/4/8 warp

v1 是“一个 block 处理一个 token，block 内 8 个 warp 轮询所有 head”。decode T=1 时只有 1 个 block，24 个 head 串行在 8 个 warp 上，SM 利用率很低。

改成“一个 warp 一个 head”，用 `grid.x` 覆盖 q+k 共 24 个 head，`A2P_A_WARPS` 控制每 block 的 warp 数。graph 结果（2 prompts，64 decode，5 次中位数）：

| A2P_A_WARPS | prefill ms | decode step ms | decode/token ms |
|---:|---:|---:|---:|
| 1 | 26.76 | 9.305 | 4.652 |
| 2 | 24.71 | 9.325 | 4.663 |
| **4** | **23.55** | **9.257** | **4.629** |
| 8 | 27.17 | 9.291 | 4.645 |

选 **4**：prefill 最好，decode 也在误差内最好。1 warp/block 的 block 太小（32 线程），8 warp/block 又回到每 token 只有 3 个 block；4 warp 在“块数”和“块大小”之间平衡。

### 2.4 P v1 → v2：扁平 grid 改 2D grid

P v1 用一维扁平 grid，每个线程计算 `row = idx / (I/8)`、`col = idx % (I/8)`。v2 改成 `grid.y = token`、`grid.x` 覆盖一行，去掉每个元素的除法和取模。

结果（graph，2 prompts，64 decode，5 次中位数）：

| 版本 | prefill ms | decode step ms |
|---|---:|---:|
| P v1（扁平） | 35.32 | 9.483 |
| P v2（2D） | 31.54 | 9.467 |

v2 的 prefill 好一些，但 decode 仍略慢于 baseline。注意：这里的 prefill 差异有一部分是 eager 下 Python/launch 的波动，不能全部归因于 grid 形状；真正稳定的证据是 kernel profile（见 2.6）。

### 2.5 A/P 端到端结果

#### CUDA Graph（decode 走 graph，prefill 仍 eager）

2 prompts，38 prompt tokens，64 decode，5 次中位数：

| 模式 | prefill ms | decode step ms | decode/token ms | prefill 相对 baseline | decode 相对 baseline |
|---|---:|---:|---:|---:|---:|
| baseline | 37.50 | 9.339 | 4.669 | 1.00× | 1.00× |
| A | **23.55** | 9.257 | 4.629 | **1.59×** | 1.009× |
| P | 31.54 | 9.467 | 4.733 | 1.19× | 0.986× |
| A+P | **22.37** | 9.309 | 4.654 | **1.68×** | 1.003× |

#### Eager（prefill 和 decode 都走 eager）

2 prompts，38 prompt tokens，32 decode，5 次中位数：

| 模式 | prefill ms | decode step ms | decode/token ms | prefill 相对 baseline | decode 相对 baseline |
|---|---:|---:|---:|---:|---:|
| baseline | 35.34 | 31.09 | 15.54 | 1.00× | 1.00× |
| A | **27.48** | **23.02** | **11.51** | **1.29×** | **1.35×** |
| P | 30.69 | 30.45 | 15.22 | 1.15× | 1.02× |
| A+P | **19.54** | **20.55** | **10.27** | **1.81×** | **1.51×** |

> eager 的 prefill baseline 是 35.34 ms，graph 表里是 37.50 ms；两表是不同进程、不同 decode 长度，不要跨表直接比较绝对值。每个表内部才是同一口径的 A/B。

### 2.6 kernel profile：收益到底来自哪

命令：

```bash
PATH=/home/yaojun/workspace/venv-vllm/bin:$PATH A2P_A_WARPS=4 \
  ../venv/bin/python benchmarks/qwen_a_p/profile_qwen_ap.py \
  --mode a --graph --tokens 3
```

用 `torch.profiler` 抓一次 prefill + 3 个 decode step。关键观察：

- baseline 的 RoPE 是独立的 Triton kernel：`triton_poi_fused__to_copy_cat_0` 112 次 + `triton_poi_fused__to_copy_cat_1` 112 次（28 层 × 4 次前向）；
- q/k RMSNorm 也是独立的 `triton_red/per_...` kernel；
- A 路径下这些全部消失，只剩 `qk_norm_rope_kernel<4,4>`，在 profile 窗口内 84 次、合计 167.9 us，约 **2.0 us/次**；
- P 的 baseline `triton_poi_fused_mul_silu_0` 在窗口内 84 + 28 次、合计 186 us；P 的自定义 `silu_mul_kernel` 84 次、合计 137 us。**GPU 时间同一量级**，自定义 kernel 并不慢，但也没有把 75 MB 权重的 GEMM 时间省掉，所以 e2e 中性。

这解释了为什么 A 的 prefill 收益远大于 decode：

- **prefill 在 nano-vllm 里不走 CUDA Graph**（`run_model` 中 `is_prefill` 直接 `self.model(...)`），每层 q_norm / k_norm / rope 的 Python 调用 + Triton launch 都还在；
- **decode 走 CUDA Graph**，baseline 的 launch 已经被图吃掉，A 只剩一个约 2 us/layer 的 GPU kernel 收益，所以 decode 只快不到 1%；
- eager 表里 A 的 decode 快 26%，主要也是 Python/launch 的减少，而不是 GPU 算力。

### 2.7 正确性

- `pytest -q tests/test_a2p_p2a_ops.py`：**52 passed**；
- A 与 eager reference 的 bf16 max diff：小 T 为 0，大 T 约 `2e-3`（PyTorch reduction 顺序不同），`assert_close(atol=2e-2)` 通过；
- P 与 `F.silu(gate)*up` 的 bf16 max diff：约 `1.55e-2`（`__expf` fast math），`assert_close(atol=2e-2)` 通过；
- Qwen greedy 输出：
  - graph，2 prompts × 64 decode：baseline / A / P / A+P 全部逐 token 一致；
  - graph，4 prompts × 32 decode：baseline / A+P 全部逐 token 一致；
  - eager，2 prompts × 32 decode：全部一致。

---

## 3. 分析：为什么 A 有收益，P 没有

### 3.1 A 的收益不是“算得更快”

q/k RMSNorm + RoPE 的计算量很小：每层约 `(Hq+Hk) * D` 个元素，T=1 时只有 3072 个 bf16。自研 kernel 的 2 us 不是靠算力赢，而是靠：

1. 少 launch：baseline 每层 q_norm、k_norm、RoPE 至少 3 个 Python/Triton 调用；A 是 1 个；
2. 少中间 tensor：baseline 的 q_norm/k_norm 各产生一个新 tensor；A 原地写 QKV 切片；
3. 少一次 q/k 读写：norm 和 RoPE 在寄存器里连续完成。

这些收益在 **eager** 下最明显；CUDA Graph 已经把 launch 摊掉，所以 decode graph 只剩 GPU kernel 的约 1%。

### 3.2 P 的融合边界不对

Qwen P 的权重：

- gate/up：`2048 × 12288 × 2B = 50.3 MB`
- down：`6144 × 2048 × 2B = 25.2 MB`
- 合计约 **75.5 MB / token**（decode T=1）

activation 中间量：

- T=1：`6144 × 2B = 12 KB`
- T=38：`38 × 6144 × 2B = 456 KB`

也就是说，P 的时间几乎全在“把 75 MB 权重从 HBM 搬到 SM”，activation 的读写和 kernel 数都不是主通路。把 SiLU*up 融进一个自定义 kernel 不会减少权重流量；把 SiLU*up 融进 gate/up GEMM 的 epilogue 才可能少一次中间写，但那需要自定义 GEMM/CUTLASS epilogue，收益上限也只是 12–456 KB 的写流量，远小于 75 MB。

**结论**：P 的“组合式实现 + 自定义 activation”可以作为基础算子练习，但不建议默认开启，更不建议写单体 MLP kernel。P 的真正优化空间在 GEMM 本身（tile、GEMV、权重布局），不在 activation 融合。

### 3.3 框架路径决定了优化重点

nano-vllm 当前：

```text
prefill: model(...)  # eager
decode:  CUDA Graph replay
```

所以：

- 对 prefill 有效的优化：减少 Python 调用、减少 kernel 数、减少中间 tensor；
- 对 decode 有效的优化：减少 GPU kernel 时间、减少 HBM 流量、提高并行度；
- 同一个 A 融合，在 prefill 上是 1.59×，在 decode graph 上只有 1.009×，这不是实现问题，而是**测量口径和框架路径不同**。

---

## 4. 洞见与取舍

1. **先问“这条路径有没有 Graph”**。同样是 kernel 融合，prefill（eager）和 decode（graph）的收益可以差一个数量级；不看框架路径就报“融合提升 X%”会误导。
2. **融合要挑“主通路”**。A 的 q/k norm+RoPE 虽小，但在每层 eager 路径上重复 28 次，且能原地改写；P 的 activation 在 75 MB 权重面前可以忽略。
3. **不要为了接口好看做 `.contiguous()`**。QKV 切片的 token stride 是真实布局；多一次 copy 可能把融合收益全部吃掉。
4. **原地写是 Graph 友好的关键**。A 不分配新 tensor，q/k 直接写回 QKV 切片；CUDA Graph 下地址稳定，capture/replay 都正常。
5. **数值对齐 baseline 的舍入顺序**。A 在 norm 后 round 到 bf16 再乘 weight，和 Qwen 的 `RMSNorm` 路径一致；否则 greedy token 可能在长序列上分叉。
6. **P 的“没收益”也是结果**。它说明当前 shape/GPU 下，MLP 的瓶颈是权重带宽和 cuBLAS GEMM，不是 activation launch；这比硬写一个更慢的 monolith 更有价值。
7. **单卡 3060 Ti 的边界**：sm86 没有 TMA/FP8 Tensor Core；prefill 的 GEMM/FlashAttention 已经很强。自研 A/P 的合理目标是“减少固定开销、改善布局、做 epilogue”，不是替换 cuBLAS/FlashAttention。

---

## 5. 复现

```bash
cd /home/yaojun/workspace/nano-vllm
export PATH=/home/yaojun/workspace/venv-vllm/bin:$PATH

# 单测
../venv/bin/python -m pytest -q tests/test_a2p_p2a_ops.py

# 算子微基准（注意：CUDA Event 含 CPU 调度，适合看趋势，不是纯 GPU 时间）
../venv/bin/python benchmarks/qwen_a_p/bench_a_p_ops.py \
  --rows 1,4,16,64,128,500 --iters 50 --warmup 10 \
  --json benchmarks/qwen_a_p/logs/bench_a_p_ops.json

# 端到端：graph
for m in baseline a p ap; do
  ../venv/bin/python benchmarks/qwen_a_p/bench_e2e_qwen.py \
    --mode $m --graph --num-prompts 2 --decode-tokens 64 --repeats 5 \
    --max-model-len 256 --gpu-mem 0.8 \
    --json benchmarks/qwen_a_p/logs/e2e_${m}_graph.json
done

# 端到端：eager
for m in baseline a p ap; do
  ../venv/bin/python benchmarks/qwen_a_p/bench_e2e_qwen.py \
    --mode $m --num-prompts 2 --decode-tokens 32 --repeats 5 \
    --max-model-len 256 --gpu-mem 0.8 \
    --json benchmarks/qwen_a_p/logs/e2e_${m}_eager.json
done

# kernel profile + Chrome trace
A2P_A_WARPS=4 ../venv/bin/python benchmarks/qwen_a_p/profile_qwen_ap.py \
  --mode ap --graph --tokens 3 \
  --json benchmarks/qwen_a_p/logs/profile_ap_graph.json \
  --trace benchmarks/qwen_a_p/logs/trace_ap_graph.json
```

查看 trace：Chrome `chrome://tracing` 或 Perfetto 打开 `benchmarks/qwen_a_p/logs/trace_*_graph.json`。

---

## 6. 限制与后续

### 6.1 这次没做的

- 只验证了 Qwen3-1.7B；Llama-3.2-1B 和 Granite 还没有切到同一个 A 接口；
- 只做单卡 TP=1，没有 TP/EP、多卡、prefix cache；
- 没有和 HuggingFace logits 逐层对齐，只做了 eager reference + greedy token 对齐；
- 没有把 KV write 融进 A；当前仍是 flash-attn 前独立的 `store_kvcache_kernel`；
- P 没有做 CUTLASS GEMM epilogue，也没有做 decode GEMV 版本。

### 6.2 下一步优先级

1. **A 继续做**：
   - 把 KV write 融进 `qk_norm_rope`（需要处理 paged cache / slot_mapping），目标是 prefill 再少一个 kernel；
   - 支持 Llama 的 head_dim 64 / 无 qk norm 分支，Granite 的 attention scale；
   - 在 Qwen 上测长 prompt（256/512/1024 token），确认 A 的 prefill 收益随 T 的变化；
   - 测 TP=2，确认 stride/layout 和 Graph 仍然成立。
2. **P 不作为主线**：
   - 保留 `NANOVLLM_P_FUSED` 作为实验开关；
   - 如果继续，优先做 **gate/up GEMM + SiLU epilogue** 的 CUTLASS 版本，而不是自定义 activation；
   - 先测 decode GEMV 的 tile/split-K，确认是否能打过 cuBLAS；打不过就停。
3. **记录口径**：
   - 以后所有“融合收益”都注明 eager/graph、prefill/decode、T、batch、dtype；
   - 不再用算子微基准的 CUDA Event 数字冒充纯 GPU 时间；kernel 级结论用 profiler 的 device time。

---

## 7. 相关文件

| 文件 | 作用 |
|---|---|
| `a2p_p2a/csrc/a_p_fusion.cu` | A 的 qk_norm_rope + P 的 silu_mul |
| `a2p_p2a/a_p_ops.py` | Python wrapper / JIT build |
| `a2p_p2a/reference.py` | `ref_qk_norm_rope`、`ref_silu_mul` |
| `nanovllm/models/qwen3.py` | 环境变量 A/B 接入 |
| `tests/test_a2p_p2a_ops.py` | 52 个测试，含 strided QKV、head_dim 64/128、warps 变体 |
| `benchmarks/qwen_a_p/bench_a_p_ops.py` | 算子微基准 |
| `benchmarks/qwen_a_p/bench_e2e_qwen.py` | Qwen 端到端 A/B |
| `benchmarks/qwen_a_p/profile_qwen_ap.py` | kernel profile + Chrome trace |
| `benchmarks/qwen_a_p/logs/` | 原始 JSON / 日志 / trace |

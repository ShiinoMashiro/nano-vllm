# Qwen3-1.7B 融合算子完整方案：A(+KV) / P / A2P+P2A

> 日期：2026-12-01
> 机器：单卡 RTX 3060 Ti 8GB（sm86），torch 2.8.0+cu128，BF16
> 模型：`/home/yaojun/huggingface/Qwen3-1.7B`（28 层，hidden 2048，intermediate 6144，16 Q heads / 8 KV heads，head_dim 128，q/k RMSNorm + RoPE）
> 代码：`nano-vllm/a2p_p2a/{a_p_ops.py,csrc/a_p_fusion.cu}`、`nanovllm/models/qwen3.py`、`nanovllm/layers/attention.py`
> 数据：`nano-vllm/benchmarks/qwen_a_p/logs/`
> 代码提交：`b73ab94`（A/P 第一版）、`cfa1d1e`（KV write + 完整四算子路径）

---

## 0. 一句话结论

Qwen3-1.7B 的四个逻辑算子已经能完整跑通：

```text
A: QKV(cuBLAS) + q/k RMSNorm + RoPE + KV write(自研单 kernel) + FlashAttention + O(cuBLAS)
A2P: residual add + post-attention RMSNorm(自研 dense kernel)
P: gate/up(cuBLAS) + SiLU*up(自研 vectorized kernel) + down(cuBLAS)
P2A: combine/residual add + next RMSNorm(自研 dense kernel)
```

- **A 的 KV write 确实应该融进去**：k 已经在寄存器里完成 norm+RoPE，v 在同一个 kernel 读一次写 cache，省掉独立的 `store_kvcache` Triton kernel 和一次 k 的全局读。bf16 paged cache、`slot=-1`、prefix cache、CUDA Graph 都验证过。
- **完整方案在 CUDA Graph 下**（2 prompts、38 prompt tokens、64 decode、10 次中位数）：prefill **34.74 → 13.14 ms（2.64×）**，decode **9.048 → 8.749 ms/step（约 3.4%）**。
- **完整方案在 eager 下**（2 prompts、32 decode、5 次中位数）：prefill **37.06 → 14.77 ms（2.51×）**，decode **33.65 → 10.33 ms/step（3.26×）**。
- **P 不再做单体 kernel**：P 的 GPU 时间由 75.5 MB/token 的 GEMM 权重主导，activation kernel 只占 decode step 的约 0.5%；能做的只有 vectorization、2D grid 和去掉 eager 下的 torch.compile 调用，这些已经做了。再做 gate/up epilogue 融合或单体 MLP 的收益上限 <1%，风险和工程量不成比例，**到此为止，保留组合式 P**。
- **正确性**：62 个 pytest 通过；Qwen greedy 输出在 A+KV、A+P+KV、完整四算子路径下都与 baseline 逐 token 一致（4 prompts × 32 token）。

---

## 1. 四个逻辑算子与开关

### 1.1 A

```text
qkv = qkv_proj(x)                         # cuBLAS
q, k, v = qkv.split(...)                  # q/k 是 QKV 切片，token stride=4096
qk_norm_rope_kv(q, k, v, ...)             # 自研单 kernel，原地改写 q/k
  = per-head RMSNorm(q), RMSNorm(k)
  = RoPE(q), RoPE(k)
  = k/v 写 paged KV cache（slot_mapping）
o = flash_attn(q, k, v)                   # prefill 用 varlen；decode 用 paged cache
out = o_proj(o)                           # cuBLAS
```

关键点：

- 一个 warp 处理一个 head；`grid.y=token`，`grid.x` 覆盖 q+k 共 24 个 head；
- q/k 的 token stride 直接用 `q.stride(0)/k.stride(0)`，不做 `.contiguous()`；
- k 的 cache 写入使用寄存器里的 norm+RoPE 结果，不再回读 k；
- v 只读一次，直接写 v cache；
- `slot == -1` 时跳过写 cache（和原 Triton `store_kvcache` 语义一致）；
- 只融合 bf16 KV cache；int8 KV 走原来的 `store_kvcache_int8` fallback；
- 所有 kernel 用当前 stream，无新分配，可被 CUDA Graph 捕获。

### 1.2 A2P / P2A

复用已有的 dense `add_rmsnorm`：

```text
A2P: normed, residual = add_rmsnorm(attn_out, residual, post_attn_norm_w)
P2A: normed, residual = add_rmsnorm(mlp_out,  residual, next_norm_w)
```

Qwen 里通过 `NANOVLLM_CUDA_A2P=1` 打开，和 A/P 正交。

### 1.3 P

```text
gate_up = gate_up_proj(x)                 # cuBLAS
h = silu_mul(gate_up)                     # 自研 vectorized kernel
out = down_proj(h)                        # cuBLAS
```

`silu_mul`：

- 8 个 bf16（16B）向量化读写；
- `grid.y=token`，`grid.x` 覆盖 `I/8` 个向量，避免每元素除法/取模；
- 输出 `[T,I]`，gate/up 和 down 仍是 cuBLAS。

### 1.4 开关

```bash
NANOVLLM_A_FUSED=1        # A: qk norm + RoPE + KV write
NANOVLLM_A_KV_FUSED=1     # 默认 1；设为 0 可只做 qk norm+RoPE，不写 KV
NANOVLLM_P_FUSED=1        # P: silu_mul
NANOVLLM_CUDA_A2P=1       # A2P/P2A: dense add+rmsnorm
A2P_A_WARPS=4             # A kernel 每个 CTA 的 warp 数
```

完整方案：

```bash
NANOVLLM_A_FUSED=1 \
NANOVLLM_A_KV_FUSED=1 \
NANOVLLM_P_FUSED=1 \
NANOVLLM_CUDA_A2P=1 \
A2P_A_WARPS=4 \
../venv/bin/python benchmarks/qwen_a_p/bench_e2e_qwen.py \
  --mode ap --a2p --graph ...
```

---

## 2. 调优过程与证据

### 2.1 基线

Qwen3-1.7B，2 prompts、38 prompt tokens、64 decode、5/10 次中位数，CUDA Graph：

| 模式 | prefill | decode step |
|---|---:|---:|
| baseline（10 次） | 34.74 ms | 9.048 ms |

Eager 基线（2 prompts、32 decode、5 次）：

| 模式 | prefill | decode step |
|---|---:|---:|
| baseline | 37.06 ms | 33.65 ms |

> 3060 Ti 的 prefill 受 GPU 时钟/主机调度影响明显；同一配置 10 次 prefill 的范围可见 §3。decode 更稳定，所以结论以 decode 和 10 次中位数为准。

### 2.2 A v1：连续 q/k 假设失败

第一版按 `q/k` 是 `[T, heads, D]` 连续张量写，接入 Qwen 报：

```text
RuntimeError: q/k must be contiguous
```

原因：QKV 切片的 token stride 是总宽度 `(16+8+8)*128=4096`，不是 `heads*D`。处理：

- 不调用 `.contiguous()`，避免两次 copy；
- kernel 接收 `q/k/v` 的 token stride，只要求 head 内连续；
- 用真实的 `qkv[:, :Hq*D].view(T,Hq,D)` 做单测；
- 结果与 eager reference 一致，greedy token 与 baseline 一致。

### 2.3 A v2：warp 粒度调优

从“一个 block 处理一个 token，8 个 warp 轮询所有 head”改成“一个 warp 一个 head”，`A2P_A_WARPS` 控制每 CTA 的 warp 数。graph 结果（A 未融 KV，2 prompts/64 decode/5 次）：

| warps | prefill ms | decode step ms |
|---:|---:|---:|
| 1 | 26.76 | 9.305 |
| 2 | 24.71 | 9.325 |
| **4** | **23.55** | **9.257** |
| 8 | 27.17 | 9.291 |

选 **4**：prefill 最好，decode 也在误差内最好。

### 2.4 A v3：KV write 融进 A

实现：

- A kernel 增加 `v`、`k_cache`、`v_cache`、`slot_mapping`、`cache_slot_stride`；
- q head 只做 norm+RoPE；k head 做完后，把寄存器里的 k 写 cache，同时把 v 原样写 cache；
- `Attention.forward(..., store_kv=False)` 跳过原来的 Triton `store_kvcache`；
- 只支持 bf16 cache；int8 cache 自动走旧路径。

对比（graph 10 次中位数）：

| A 配置 | prefill ms | decode step ms |
|---|---:|---:|
| A 不融 KV | 26.89 | 9.057 |
| **A 融 KV** | **25.31** | **9.030** |

eager 下差距更大（5 次中位数）：

| A 配置 | prefill ms | decode step ms |
|---|---:|---:|
| A 不融 KV | 22.58 | 21.77 |
| **A 融 KV** | **18.19** | **18.94** |

原因：eager 下每层少一次 Triton `store_kvcache` 调用，`slot` 检查和 v 读写都还在，但 launch 成本被省掉。graph 下 launch 已被捕获，只剩 k 读和 kernel 合并的少量收益，所以 decode 只有约 0.3%。

profile 证据（prefill + 3 decode）：

- baseline：`store_kvcache_kernel` 84 次、约 112.7 µs；
- A+KV：`store_kvcache_kernel` **消失**；
- `qk_norm_rope_kernel<4,4>` 从约 2.0 µs/次变为约 2.3 µs/次（多了 cache 写），但总时间仍下降。

### 2.5 P v1 → v2

P v1 一维扁平 grid，每元素做除法和取模；v2 改成 `grid.y=token` 的二维 grid。graph 结果（5 次中位数）：

| 版本 | prefill ms | decode step ms |
|---|---:|---:|
| P v1（扁平） | 35.32 | 9.483 |
| P v2（2D） | 31.54 | 9.467 |

P 的 decode 始终在 baseline 附近；P 的主要收益是 eager 下少一次 torch.compile `SiluAndMul` 调用，而不是 GPU 融合。

### 2.6 A2P/P2A 接入

Qwen 的 `RMSNorm.forward` 在 `NANOVLLM_CUDA_A2P=1` 时调用 `a2p_dense`，把 residual add + RMSNorm 合成一个 kernel。graph 10 次中位数：

| 模式 | prefill ms | decode step ms |
|---|---:|---:|
| baseline | 34.74 | 9.048 |
| baseline + A2P/P2A | 31.71 | 8.936 |

eager 下收益更大；这也是完整方案 prefill 进一步下降的主要原因之一。

---

## 3. 完整结果

### 3.1 CUDA Graph（10 次中位数）

2 prompts、38 prompt tokens、64 decode：

| 模式 | prefill ms | decode step ms | prefill 相对 baseline | decode 相对 baseline |
|---|---:|---:|---:|---:|
| baseline | 34.74 | 9.048 | 1.00× | 1.00× |
| P only | 32.37 | 8.931 | 1.07× | 1.013× |
| A2P/P2A only | 31.71 | 8.936 | 1.10× | 1.013× |
| A + KV | 25.31 | 9.030 | **1.37×** | 1.002× |
| A + KV + A2P/P2A | 15.72 | 8.825 | **2.21×** | 1.025× |
| **A + P + KV + A2P/P2A** | **13.14** | **8.749** | **2.64×** | **1.034×** |

单次 prefill 范围（10 次）：

| 模式 | min | median | max |
|---|---:|---:|---:|
| baseline | 25.16 | 34.74 | 45.52 |
| A + KV | 18.26 | 25.31 | 30.20 |
| A + KV + A2P/P2A | 13.93 | 15.72 | 23.69 |
| 完整四算子 | 11.22 | 13.14 | 25.77 |

> prefill 范围重叠说明 3060 Ti 上单次测量噪声很大；但完整方案的中位数和大多数样本都低于 baseline，趋势是稳定的。decode 的范围更窄，适合做结论。

### 3.2 Eager（5 次中位数）

2 prompts、38 prompt tokens、32 decode：

| 模式 | prefill ms | decode step ms | prefill 相对 baseline | decode 相对 baseline |
|---|---:|---:|---:|---:|
| baseline | 37.06 | 33.65 | 1.00× | 1.00× |
| A + KV | 18.19 | 18.94 | **2.04×** | **1.78×** |
| **A + P + KV + A2P/P2A** | **14.77** | **10.33** | **2.51×** | **3.26×** |

eager 收益比 graph 大，因为 prefill 和 decode 都没有 CUDA Graph：A、P、A2P/P2A 都减少了 Python/Triton 调用。

### 3.3 结论口径

- **prefill**：A+KV 和 A2P/P2A 的收益最明显；P 也有贡献。完整方案 graph 中位数 34.74→13.14 ms。
- **decode graph**：launch 已被 Graph 吃掉，完整方案的 GPU 计算没有大变化，只有约 3% 的收益；不要把这 3% 说成“融合算子的 GPU 加速”。
- **decode eager**：A/P/A2P/P2A 减少的 Python/launch 成本叠加，完整方案 33.65→10.33 ms；这是 eager 口径，不是 graph。

---

## 4. 正确性

- `pytest -q tests/test_a2p_p2a_ops.py`：**62 passed**；
- A 与 eager reference 的 bf16 max diff：小 T 为 0，大 T 约 `2e-3`（PyTorch reduction 顺序差异），`assert_close(atol=2e-2)` 通过；
- P 与 `F.silu(gate)*up` 的 bf16 max diff 约 `1.55e-2`（`__expf` fast math）；
- KV write 单测覆盖：2D/4D cache、`slot=-1`、未写行保持不变、q/k/v 真实 QKV stride；
- Qwen greedy 输出：
  - graph 4 prompts × 32 decode：baseline / A+KV / A+P+KV / 完整四算子全部逐 token 一致；
  - graph 2 prompts × 64 decode：A+KV / 完整四算子与 baseline 一致；
  - eager 2 prompts × 32 decode：完整四算子与 baseline 一致。

---

## 5. P 为什么到此为止

P 的优化选项和量化依据：

| 方案 | 能省什么 | 上限/风险 | 结论 |
|---|---|---|---|
| 向量化 `silu_mul` | 激活的读写指令数 | 已完成；GPU 时间约 1.7 µs/层 | 保留 |
| 2D grid 去掉除/模 | 少量整数指令 | 已完成；decode 仍接近 parity | 保留 |
| 把 SiLU*up 融进 gate/up GEMM epilogue | 省写/读 `h[T,I]` | T=1 省 12 KB，T=38 省 456 KB；权重 75.5 MB；需要自定义 GEMM/CUTLASS | 不做：收益 <0.6%，要替换 cuBLAS |
| activation + down 单体 kernel | 省一次 `h` 写/读和一次 launch | down 权重 25.2 MB，仍是搬运主导；自定义 GEMV/GEMM 很难打过 cuBLAS | 不做 |
| 预分配 activation workspace | 省 allocator 调用 | Graph 下无分配；eager 每层一次缓存分配，远小于 9 ms step | 不做 |
| 把 P 和 P2A 的 residual+norm 合并 | 省 mlp_out 写/读 | 跨边界；需要 down GEMM epilogue + 行归约；已有 A2P/P2A 边界更稳 | 不做 |

量化：

- 完整 profile 中 `silu_mul_kernel` 84 次、143.5 µs；decode 3 步对应 28 层 × 3 次，单步约 47.8 µs；
- graph decode step 约 8.75 ms，activation 只占 **约 0.55%**；
- Qwen P 权重：gate/up 50.3 MB + down 25.2 MB = **75.5 MB/token**；activation 中间量 T=1 12 KB、T=38 456 KB；
- 所以任何 P-only 的新 kernel，理论上限也就是 activation 的时间和中间量；真正能省的是 GEMM 本身，而 GEMM 已经是 cuBLAS。

P 仍有价值的地方：eager prefill 下替换 torch.compile 的 `SiluAndMul`，减少 Python/launch 开销；完整 graph 中 P 对 prefill 有约 2.6 ms 的贡献（15.72→13.14 ms），但这不是 GPU 计算融合。**保留 P 作为组合式算子和完整方案的一部分，不再写单体 P。**

---

## 6. 复现

```bash
cd /home/yaojun/workspace/nano-vllm
export PATH=/home/yaojun/workspace/venv-vllm/bin:$PATH

# 62 个单测
../venv/bin/python -m pytest -q tests/test_a2p_p2a_ops.py

# 完整四算子，graph
NANOVLLM_A_FUSED=1 NANOVLLM_A_KV_FUSED=1 \
NANOVLLM_P_FUSED=1 NANOVLLM_CUDA_A2P=1 A2P_A_WARPS=4 \
../venv/bin/python benchmarks/qwen_a_p/bench_e2e_qwen.py \
  --mode ap --a2p --graph --num-prompts 2 --decode-tokens 64 \
  --repeats 10 --max-model-len 256 --gpu-mem 0.8 \
  --json benchmarks/qwen_a_p/logs/e2e_full_graph10.json

# 完整四算子，eager
NANOVLLM_A_FUSED=1 NANOVLLM_A_KV_FUSED=1 \
NANOVLLM_P_FUSED=1 NANOVLLM_CUDA_A2P=1 A2P_A_WARPS=4 \
../venv/bin/python benchmarks/qwen_a_p/bench_e2e_qwen.py \
  --mode ap --a2p --num-prompts 2 --decode-tokens 32 \
  --repeats 5 --max-model-len 256 --gpu-mem 0.8 \
  --json benchmarks/qwen_a_p/logs/e2e_full_eager.json

# profile + trace
A2P_A_WARPS=4 ../venv/bin/python benchmarks/qwen_a_p/profile_qwen_ap.py \
  --mode ap --a2p --graph --tokens 3 \
  --json benchmarks/qwen_a_p/logs/profile_full_graph.json \
  --trace benchmarks/qwen_a_p/logs/trace_full_graph.json
```

---

## 7. 文件与后续

| 文件 | 作用 |
|---|---|
| `a2p_p2a/csrc/a_p_fusion.cu` | A 的 qk norm+RoPE+KV write；P 的 silu_mul |
| `a2p_p2a/a_p_ops.py` | Python wrapper / JIT build |
| `a2p_p2a/reference.py` | A/P reference |
| `nanovllm/layers/attention.py` | `store_kv` 开关，避免 A 路径重复写 KV |
| `nanovllm/models/qwen3.py` | Qwen A/P/KV/A2P 接入与开关 |
| `tests/test_a2p_p2a_ops.py` | 62 个测试，含 KV cache/slot=-1/stride |
| `benchmarks/qwen_a_p/` | 端到端、profile、Chrome trace、结果 |
| `docs/A_P_FUSION_PLAN.md` | 设计、模型矩阵、调优模板 |

后续（不影响本次完整方案）：

- A 的 KV write 目前只支持 bf16；int8 KV 仍走原路径，若要融 int8 需要把动态量化写进 A；
- 三个模型里这次只完成 Qwen3-1.7B；Llama 需要 head_dim 64/无 qk norm 分支，Granite 需要 attention scale/MoE P 分支；
- 多卡 TP、长 prompt（512/1024）、prefix cache 复用率还没有系统测；
- P 若要继续，应该从 GEMM 本身（CUTLASS epilogue / decode GEMV）入手，而不是继续加 activation kernel。

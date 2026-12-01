# Granite-3.0-1B-A400M：A/P/KV 完整方案与结果

> 日期：2026-12-01
> 机器：单卡 RTX 3060 Ti 8GB（sm86），torch 2.8.0+cu128，BF16
> 模型：`/home/yaojun/huggingface/granite-3.0-1b-a400m-instruct`
> 结构：24 层、hidden 1024、16/8 heads、head_dim 64、无 q/k norm、32 experts/top-8、intermediate 512、residual multiplier 0.22
> 代码：`nano-vllm/a2p_p2a/csrc/a_p_fusion.cu`、`nanovllm/models/granite_moe.py`、`nanovllm/layers/attention.py`
> 基准：`nano-vllm/benchmarks/granite_moe/bench_e2e_granite.py`、`profile_granite_ap.py`
> 代码提交：`d874311`

---

## 0. 一句话结论

Granite 的 A/P **已经完整接入**：

```text
A  : QKV(cuBLAS) + RoPE + KV write(单 kernel) + FlashAttention + O(cuBLAS)
A2P: residual + post-attention RMSNorm + gate/top-k/dispatch（已有 MoE kernel）
P  : padded expert bmm + silu_mul(自定义激活) + output bmm
P2A: combine + residual + next RMSNorm（已有 MoE kernel）
```

关键数字：

- **A 是主要收益**：A2P-only graph prefill 26.28 ms → A2P+A（KV）17.93 ms（**1.47×**）；decode 7.662 → 6.919 ms（1.11×）。
- **KV write 融进 A 很值**：A2P+A 不融 KV 时 prefill 25.11 ms、decode 7.049 ms；融 KV 后 17.93 / 6.919 ms，prefill **1.40×**。
- **P 的 MoE 激活是数值精确的，但性能是混合的**：A2P+P graph 20.03/6.883 ms；完整 A+P 两次 10 次中位数分别是 18.36/7.566 和 20.59/6.815 ms。P 没有稳定叠加收益，保留为可选组合算子，不写单体 kernel。
- 完整图模式相对 A2P-only：prefill 26.28 → 18.36~20.59 ms（1.28~1.43×），decode 7.662 → 6.815~7.566 ms（1.01~1.12×）。
- eager 完整路径：baseline 174.49/102.74 ms → A2P 29.12/18.52 ms → 完整 **14.90/12.20 ms**（5 次中位数）。完整相对 A2P 是 1.95×/1.52×，相对 baseline 是 11.71×/8.42×。
- 正确性：68 个 pytest；完整路径的 greedy token 与 A2P 路径**完全一致**（2 prompts × 65 token）；A2P 与 baseline 前 46/63 个 token 一致，之后因 BF16 累加顺序分歧，与已有 A2P 报告一致，不是 A/P 引入的新错误。

---

## 1. 实现

### 1.1 A：RoPE + KV write

Granite 没有 q/k RMSNorm，所以复用同一个 `qk_norm_rope_kernel` 的 `NORM=false` 分支：

- head_dim=64，`ELEMS=2`；
- 一个 warp 处理一个 head，q/k/v 都是 QKV 切片，token stride=2048；
- k 在寄存器里做完 RoPE 后直接写 paged bf16 KV cache；v 读一次写 cache；
- `slot=-1` 跳过写；
- 不再调用独立 `store_kvcache_kernel`；
- 运行时选择 `qk_norm_rope_kernel<2, 4, false>`（profile 可见）。

Granite attention 接入：

```python
if can_fuse_kv:
    rope_kv(q, k, v, cos_sin_cache, positions, k_cache, v_cache, slot_mapping)
    kv_fused = True
else:
    q, k = self.rotary_emb(positions, q, k)
o = self.attn(q, k, v, store_kv=not kv_fused)
```

没有 q/k norm，因此没有走 Qwen 的 `qk_norm_rope_kv`。

### 1.2 P：MoE expert 激活

Granite 的 P 是 padded bmm：

```text
padded [E, cap, H]
  -> bmm input_linear [E, cap, 2I]
  -> silu(gate) * up
  -> bmm output_linear [E, cap, H]
  -> unpad
```

自定义 `silu_mul` 对 `[E, cap, 2I]` 展平后计算。为了和 baseline 的 bf16 路径一致：

- SiLU 先 round 到 bf16，再和 up 相乘，再 round；
- 使用精确 `expf`，不再用 `__expf`；
- 去掉 A/P extension 的 `--use_fast_math`。

修正前 `silu_mul` 和 PyTorch 的 max diff 可达 0.25，P 让 greedy 分叉从 A2P 的 46/63 提前到 30；修正后激活在 `[64,1024]`、`[512,1024]`、`[2048,1024]` 上**逐元素等于** PyTorch，完整路径的 token 分歧位置回到 A2P 的 46/63。

### 1.3 开关

```bash
NANOVLLM_MOE_A2P=1    # A2P/P2A + padded expert
NANOVLLM_A_FUSED=1    # A: RoPE + KV write
NANOVLLM_A_KV_FUSED=1 # 默认 1
NANOVLLM_P_FUSED=1    # P: expert silu_mul
A2P_A_WARPS=4
```

Granite 的 baseline MoE 有 `.tolist()` host sync，**不能直接 CUDA Graph**；graph 必须走 A2P/P2A 路径，所以下面的 graph 参考是 A2P-only，而不是 baseline graph。

---

## 2. 调优过程

### 2.1 baseline 与 graph 限制

baseline eager（2 prompts、64 decode、3 次中位数）：

| prefill | decode step |
|---:|---:|
| 174.49 ms | 102.74 ms |

直接对 baseline 做 CUDA Graph 会报：

```text
CUDA error: operation not permitted when stream is capturing
  at expert_sizes = torch.bincount(...).tolist()
```

这是已有 baseline 的 host sync，不是新 A/P 代码的问题。Graph 参考使用 `NANOVLLM_MOE_A2P=1`。

### 2.2 A2P-only graph

2 prompts、40 prompt tokens、64 decode、10 次中位数：

| prefill | decode step |
|---:|---:|
| 26.28 ms | 7.662 ms |

### 2.3 A：RoPE + KV write

| 配置 | prefill | decode step |
|---|---:|---:|
| A2P-only | 26.28 | 7.662 |
| A2P + A，不融 KV | 25.11 | 7.049 |
| **A2P + A，融 KV** | **17.93** | **6.919** |

KV 融合的贡献：

- prefill 25.11→17.93 ms（1.40×）；
- decode 7.049→6.919 ms（1.02×）；
- A 不融 KV 只略好于 A2P，说明 Granite 的 A 收益主要来自“去掉独立 store kernel + 少读 k”，不是 RoPE 计算本身。

profile 中：

- A2P-only 的 attention 后仍有 baseline `store_kvcache_kernel`；
- 完整路径只剩 `qk_norm_rope_kernel<2,4,false>`（72 次、168.0 µs），`store_kvcache_kernel` 消失。

### 2.4 P：MoE 激活

| 配置 | prefill | decode step |
|---|---:|---:|
| A2P-only | 26.28 | 7.662 |
| A2P + P | 20.03 | 6.883 |
| A2P + A + P（run 1） | 18.36 | 7.566 |
| A2P + A + P（run 2） | 20.59 | 6.815 |

P 自身相对 A2P 看起来有收益，但和 A 叠加后不稳定：

- A-only prefill 17.93，完整 18.36/20.59；P 没有稳定降低 prefill；
- decode A-only 6.919，完整 6.815/7.566；也在噪声范围内。

原因：Granite MoE 的 P 被 expert bmm 权重流量主导；activation 只占很小一部分。自定义 `silu_mul` 在 profile 中 72 次、372 µs，替换了 baseline 的 `aten::silu` + elementwise multiply，但这不足以形成稳定的端到端收益。

### 2.5 完整 eager

2 prompts、64 decode、5 次中位数：

| 模式 | prefill | decode step |
|---|---:|---:|
| baseline（3 次） | 174.49 | 102.74 |
| A2P-only（3 次） | 29.12 | 18.52 |
| A2P + A（3 次） | 16.83 | 14.52 |
| **A2P + A + P（5 次）** | **14.90** | **12.20** |

完整相对 A2P：prefill 29.12→14.90（1.95×），decode 18.52→12.20（1.52×）；A-only 到完整（P 的 eager 贡献）prefill 16.83→14.90（1.13×），decode 14.52→12.20（1.19×）；相对 baseline eager：11.71×/8.42×。这是 eager 口径，包含 A2P/P2A 和 graph 不可用的 baseline 差异，不能直接当成“纯 kernel 加速”。

---

## 3. 正确性

### 3.1 单元测试

`pytest -q tests/test_a2p_p2a_ops.py`：**68 passed**。

- `rope_kv` 覆盖 Granite 的 D=64/128，q/k cache 写入与 eager reference 在 bf16 容差内；cache 的 k/v 行与参考一致；
- P 的 `silu_mul` 在 Granite 形状上逐元素等于 PyTorch；
- A2P/P2A 的既有 20 个测试仍然通过。

### 3.2 端到端

- 完整路径 vs A2P 路径：2 prompts × 65 token **完全相同**（graph 和 eager 都是）；
- A2P vs baseline：第一个 token 一致，prompt 0 前 46 token、prompt 1 前 63 token 一致，之后分歧；
- 这与已有 Granite A2P 报告一致：BF16 累加顺序导致长 greedy 序列分歧，算子级 top-k 100% 匹配；不是 A/P 引入的新错误；
- 首个 token 完全一致，说明 prefill/attention/MoE 的主路径没有错位。

> 面试口径：Granite 不宣称 bitwise/长 greedy 完全一致；说“完整路径与 A2P 路径逐 token 一致，A2P 与 baseline 首 token 一致、长序列因 BF16 分歧，已有 top-k 对齐证据”。

---

## 4. 洞见

1. **Granite 的 A 收益来自 KV，而不是 q/k norm**：它没有 q/k norm，RoPE 本身很便宜；把 KV write 并进 RoPE kernel、去掉独立 store kernel 才是主要收益。
2. **MoE 的 P 比 dense P 更难有稳定收益**：expert bmm 的权重和 padding 流量占主导，activation 融合只是边角；A/P 叠加时噪声大于收益。
3. **baseline 不能 Graph 是 Granite 的重要边界**：A2P/P2A 的 device-side 路径是 graph 的前提；报告里必须区分 baseline eager 和 A2P graph，不能把两者直接混成“加速比”。
4. **数值路径要按 baseline 的 bf16 中间舍入复现**：P 的 `__expf` + 不 round 会让 greedy 更早分叉；改成精确 exp + SiLU round 后，分歧回到 A2P 自身的位置。
5. **A/P 不改变完整输出**：完整路径与 A2P 完全相同，说明新增的 A/P 在 Granite 上没有引入新的数值/布局错误。

---

## 5. 复现

```bash
cd /home/yaojun/workspace/nano-vllm
export PATH=/home/yaojun/workspace/venv-vllm/bin:$PATH

# 68 tests
../venv/bin/python -m pytest -q tests/test_a2p_p2a_ops.py

# baseline（eager；baseline 不能 graph）
../venv/bin/python benchmarks/granite_moe/bench_e2e_granite.py \
  --num-prompts 2 --decode-tokens 64 --repeats 3 \
  --max-model-len 256 --gpu-mem 0.8

# A2P-only graph
../venv/bin/python benchmarks/granite_moe/bench_e2e_granite.py \
  --fused --graph --num-prompts 2 --decode-tokens 64 --repeats 10 \
  --max-model-len 256 --gpu-mem 0.8

# 完整 A+P graph
../venv/bin/python benchmarks/granite_moe/bench_e2e_granite.py \
  --fused --a --p --graph --num-prompts 2 --decode-tokens 64 --repeats 10 \
  --max-model-len 256 --gpu-mem 0.8

# profile + Chrome trace
../venv/bin/python benchmarks/granite_moe/profile_granite_ap.py \
  --fused --a --p --graph --tokens 3 \
  --json benchmarks/granite_moe/logs/profile_full_graph.json \
  --trace benchmarks/granite_moe/logs/trace_full_graph.json
```

---

## 6. 限制与后续

- 只测了 2 prompts、40 prompt tokens、64 decode、单卡；没有 TP/EP、长 prompt、prefix cache 复用率；
- Granite 的 baseline 不能 graph，graph 数字只能和 A2P graph 比；baseline eager 只用于整体口径；
- P 的 MoE 激活已数值对齐，但性能不稳定；不继续做单体 P；
- A 的 KV 只支持 bf16；int8 仍是原路径；
- 下一步可做：长 prompt、4 prompts/更高并发、top-k/teacher forcing 对齐、TP=2、int8 KV 融合。

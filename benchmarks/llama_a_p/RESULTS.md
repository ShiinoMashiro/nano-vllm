# Llama-3.2-1B-Instruct：A/P/KV 完整方案与结果

> 日期：2026-12-01
> 机器：单卡 RTX 3060 Ti 8GB（sm86），torch 2.8.0+cu128，BF16
> 模型：`/home/yaojun/huggingface/Llama-3.2-1B-Instruct`
> 结构：16 层、hidden 2048、32/8 heads、head_dim 64、无 q/k norm、intermediate 8192、Llama-3 RoPE scaling（factor 32）
> 代码：`nano-vllm/a2p_p2a/csrc/a_p_fusion.cu`、`nanovllm/models/llama.py`、`nanovllm/layers/attention.py`
> 基准：`nano-vllm/benchmarks/llama_a_p/`
> 代码提交：`047498b`

---

## 0. 一句话结论

Llama 的 A/P **已经完整接入**：

```text
A  : QKV(cuBLAS) + RoPE + KV write(单 kernel) + FlashAttention + O(cuBLAS)
A2P: residual + post-attention RMSNorm(dense)
P  : gate/up(cuBLAS) + silu_mul(自定义) + down(cuBLAS)
P2A: residual + next RMSNorm(dense)
```

- **A + KV 是明确收益**：graph prefill 17.33 → 12.33 ms（1.41×），decode 7.98 → 6.89 ms（1.16×）；A+KV 的 greedy token 与 baseline **完全一致**。
- **A2P/P2A 也是明确收益**：graph prefill 17.33 → 13.54 ms，decode → 6.84 ms；token 与 baseline **完全一致**。
- **A+P+A2P 完整路径**：graph prefill 12.29 ms、decode 6.88 ms；eager 11.61/7.33 ms。
- **P 在 Llama 上有数值分叉**：自定义 `silu_mul` 与 baseline 的 `torch.compile` 版 `SiluAndMul` 舍入不同，完整路径在第 13 个 token 与 baseline 分叉。A/A2P 单独都与 baseline 完全一致。因此 Llama 的推荐配置是 **P 可选、默认关闭**；完整方案仍保留 P 开关和实验。
- 69 个 pytest 通过；A/A2P/完整路径的差异和原因都有记录。

---

## 1. 实现

### 1.1 A：RoPE + KV write

Llama 没有 q/k norm，head_dim=64；复用同一个 kernel 的 `NORM=false` 分支：

- `qk_norm_rope_kernel<2, 4, false>`；
- q/k/v 是 QKV 切片，token stride=4096；
- cos/sin cache 由 `get_rope(... rope_scaling=llama3)` 生成，kernel 只读 cache，因此 **Llama-3 RoPE scaling 自动生效**；
- k 在寄存器里直接写 paged bf16 cache，v 读一次写 cache；
- `store_kvcache_kernel` 消失；
- `Attention.forward(store_kv=False)` 跳过重复写入；
- `slot=-1`、prefix cache、CUDA Graph 都覆盖。

### 1.2 P：dense MLP 激活

`LlamaMLP` 在 `NANOVLLM_P_FUSED=1` 时把 `SiluAndMul` 换成自定义 `silu_mul`；gate/up 和 down 仍是 cuBLAS。

需要特别记录：

- Llama baseline 的 `SiluAndMul` 是 `@torch.compile` 版本；
- 自定义 `silu_mul` 对齐的是 eager `F.silu(g)*up` 的 bf16 路径（在 Qwen/Granite 形状上逐元素相等）；
- 但 `torch.compile` 版 `SiluAndMul` 与 eager 版本身有 bf16 舍入差异，所以 P 在 Llama 上会造成长 greedy 分叉；
- 这不是 A/KV 或 A2P/P2A 的问题：A 和 A2P 单独都与 baseline 逐 token 一致。

### 1.3 开关

```bash
NANOVLLM_A_FUSED=1
NANOVLLM_A_KV_FUSED=1
NANOVLLM_P_FUSED=0   # Llama 推荐关闭，保证 token 与 baseline 一致
NANOVLLM_CUDA_A2P=1
A2P_A_WARPS=4
```

---

## 2. 结果

### 2.1 CUDA Graph（2 prompts、92 prompt tokens、64 decode、10 次中位数）

| 模式 | prefill | decode step | 说明 |
|---|---:|---:|---|
| baseline | 17.33 ms | 7.980 ms | — |
| A + KV | 12.33 ms | 6.892 ms | 1.41× / 1.16× |
| P only | 14.15 ms | 6.919 ms | 1.23× / 1.15× |
| A2P/P2A only | 13.54 ms | 6.840 ms | 1.28× / 1.17× |
| A + KV + A2P | 11.97 ms | 6.887 ms | 1.45× / 1.16× |
| **A + P + KV + A2P** | **12.29 ms** | **6.881 ms** | 1.41× / 1.16× |

结论：

- A 和 A2P 的收益清楚；两者叠加后 prefill 11.97 ms、decode 6.89 ms；
- P 在 graph 下没有叠加收益（完整 12.29 ms 反而略高于 A+A2P 的 11.97 ms），且会造成 token 分叉；**Llama 默认 P off**；
- A 不融 KV 时 prefill 14.09 ms、decode 6.456 ms；融 KV 后 prefill 12.33 ms，prefill 1.14×，decode 在噪声/波动内。KV 的主要收益在 prefill。

### 2.2 Eager（2 prompts、92 prompt tokens、32 decode、5 次中位数）

| 模式 | prefill | decode step |
|---|---:|---:|
| baseline | 14.84 ms | 15.95 ms |
| A + KV | 13.54 ms | 11.92 ms |
| A2P/P2A only | 11.23 ms | 11.49 ms |
| **A + P + KV + A2P** | **11.61 ms** | **7.33 ms** |

eager 下完整路径相对 baseline：prefill 1.28×、decode 2.18×。P 在 eager 下减少了一次 torch.compile 调用，decode 收益明显；但 token 分叉仍在，故只作为可选配置。

---

## 3. 正确性

### 3.1 单元测试

`pytest -q tests/test_a2p_p2a_ops.py`：**69 passed**。

- `rope_kv` 覆盖 D=64/128、QKV 真实 stride、KV cache；
- 新增 Llama-3 RoPE scaling 单测：用 `rope_scaling={"rope_type":"llama3","factor":32,...}` 构造 cos/sin cache，`rope_kv` 与 `apply_rotary_emb` 对齐；
- P 的 `silu_mul` 在 eager bf16 路径上逐元素等于 `F.silu(g)*up`。

### 3.2 端到端 token

| 路径 | prompt 0 | prompt 1 |
|---|---|---|
| A + KV vs baseline | 完全一致 | 完全一致 |
| A2P/P2A vs baseline | 完全一致 | 完全一致 |
| A + KV + A2P vs baseline | 完全一致 | 完全一致 |
| A + P + KV + A2P vs baseline | 完全一致 | 第 13 token 开始分叉 |

原因：baseline Llama 的 `SiluAndMul` 是 `torch.compile`，和 eager/自定义激活的 bf16 舍入不同；A/A2P 不改变 token。

**面试口径**：Llama 的 A/A2P 可以宣称与 baseline 逐 token 一致；P 只能宣称“已实现、eager 有收益、与 torch.compile 激活存在 bf16 舍入差异，默认关闭”。

---

## 4. 洞见

1. **Llama 的 A 收益仍然主要来自 KV**：RoPE 本身很便宜；把 KV write 和 RoPE 合并、去掉独立 store kernel，才使 prefill 明显下降。
2. **A2P/P2A 在 Llama 上也能单独拿到收益**，而且不改变 token；这是 dense 模型和 Qwen 的共同点。
3. **P 的数值对齐要看 baseline 用的是 eager 还是 torch.compile**：Qwen/Granite 的自定义激活能和 eager 对齐，但 Llama baseline 的 compiled `SiluAndMul` 本身与 eager 不同；不要用“数学上更精确”掩盖 token 分叉。
4. **P 在 Llama 上的性能收益不稳定**：graph 下没有叠加收益，eager 下因减少 Python/compile 调用有收益；这与 Qwen/Granite 的结论一致——P 的优化空间不在 activation GPU 计算。
5. **Llama-3 RoPE scaling 不需要改 kernel**：scaling 已在 cos/sin cache 里，kernel 只读 cache；单测用真实 scaling 参数验证。

---

## 5. 复现

```bash
cd /home/yaojun/workspace/nano-vllm
export PATH=/home/yaojun/workspace/venv-vllm/bin:$PATH

# 69 tests
../venv/bin/python -m pytest -q tests/test_a2p_p2a_ops.py

# Graph: baseline / A / A2P / A+P
for m in baseline a a2p full; do
  case $m in
    baseline) flags="--mode baseline";;
    a) flags="--mode a";;
    a2p) flags="--mode baseline --a2p";;
    full) flags="--mode ap --a2p";;
  esac
  ../venv/bin/python benchmarks/llama_a_p/bench_e2e_llama.py $flags \
    --graph --num-prompts 2 --decode-tokens 64 --repeats 10 \
    --max-model-len 256 --gpu-mem 0.8
done

# Profile + trace
A2P_A_WARPS=4 ../venv/bin/python benchmarks/llama_a_p/profile_llama_ap.py \
  --mode ap --a2p --graph --tokens 3 \
  --json benchmarks/llama_a_p/logs/profile_full_graph.json \
  --trace benchmarks/llama_a_p/logs/trace_full_graph.json
```

---

## 6. 限制与后续

- 只测 2 prompts、92 prompt tokens、64 decode、单卡；没有 TP、长上下文（>8192）、prefix cache 复用率；
- Llama-3 RoPE scaling 只验证了 cache 路径和短序列，没有测 8K/16K 长上下文；
- P 的 token 分叉来自 compiled vs eager 激活的 bf16 舍入；如果要求严格 A/B，应比较 logits/teacher forcing 或关闭 P；
- A 的 KV 只支持 bf16；int8 仍走原路径；
- Llama 推荐配置：A + A2P/P2A 开，P 关。

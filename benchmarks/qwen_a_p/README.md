# Qwen3-1.7B A/P fusion benchmarks

Complete four-operator path:

```text
A  : QKV(cuBLAS) + q/k RMSNorm + RoPE + KV write(one kernel) + FlashAttention + O(cuBLAS)
A2P: residual add + post-attention RMSNorm
P  : gate/up(cuBLAS) + silu_mul(one kernel) + down(cuBLAS)
P2A: residual add + next RMSNorm
```

Flags:

```bash
NANOVLLM_A_FUSED=1      # A path
NANOVLLM_A_KV_FUSED=1   # fuse KV write into A (default when A is on)
NANOVLLM_P_FUSED=1      # P activation
NANOVLLM_CUDA_A2P=1     # dense A2P/P2A add+RMSNorm
A2P_A_WARPS=4           # A kernel warps per CTA
```

## Results (Qwen3-1.7B, 3060 Ti, BF16)

CUDA Graph, 2 prompts / 38 prompt tokens / 64 decode, 10-repeat median:

| mode | prefill ms | decode step ms |
|---|---:|---:|
| baseline | 34.74 | 9.048 |
| P only | 32.37 | 8.931 |
| A2P/P2A only | 31.71 | 8.936 |
| A + KV | 25.31 | 9.030 |
| A + KV + A2P/P2A | 15.72 | 8.825 |
| **A + P + KV + A2P/P2A** | **13.14** | **8.749** |

Eager, 2 prompts / 38 prompt tokens / 32 decode, 5-repeat median:

| mode | prefill ms | decode step ms |
|---|---:|---:|
| baseline | 37.06 | 33.65 |
| A + KV | 18.19 | 18.94 |
| **A + P + KV + A2P/P2A** | **14.77** | **10.33** |

Why the graph/eager gap is large: nano-vllm's prefill bypasses the decode
CUDA graph, so A/P/A2P/P2A remove Python/Triton launches there. Decode is
already graph-captured, so only the GPU kernel time changes. Prefill on the
3060 Ti is noisy; tables use medians, and `RESULTS.md` includes ranges.

A's KV write removes the standalone `store_kvcache_kernel`: k is already in
registers after norm+RoPE and v is read once. bf16 paged cache, `slot=-1`,
prefix cache and CUDA Graph are covered.

P is kept as a composite operator. Its activation kernel is ~1.7 us/layer and
~0.55% of a decode step; Qwen P is dominated by 75.5 MB/token of GEMM weights.
A monolithic P or gate/up epilogue GEMM has a <1% upper bound on this shape,
so it is intentionally not implemented. See `RESULTS.md` §5.

Full write-up: [`RESULTS.md`](RESULTS.md). Code: `cfa1d1e` on `feat/granite-a2p-p2a`.

## Commands

```bash
cd nano-vllm
export PATH=/home/yaojun/workspace/venv-vllm/bin:$PATH

# 62 tests
../venv/bin/python -m pytest -q tests/test_a2p_p2a_ops.py

# Full four operators, graph
NANOVLLM_A_FUSED=1 NANOVLLM_A_KV_FUSED=1 \
NANOVLLM_P_FUSED=1 NANOVLLM_CUDA_A2P=1 A2P_A_WARPS=4 \
../venv/bin/python benchmarks/qwen_a_p/bench_e2e_qwen.py \
  --mode ap --a2p --graph --num-prompts 2 --decode-tokens 64 --repeats 10 \
  --max-model-len 256 --gpu-mem 0.8 \
  --json benchmarks/qwen_a_p/logs/e2e_full_graph10.json

# Full four operators, eager
NANOVLLM_A_FUSED=1 NANOVLLM_A_KV_FUSED=1 \
NANOVLLM_P_FUSED=1 NANOVLLM_CUDA_A2P=1 A2P_A_WARPS=4 \
../venv/bin/python benchmarks/qwen_a_p/bench_e2e_qwen.py \
  --mode ap --a2p --num-prompts 2 --decode-tokens 32 --repeats 5 \
  --max-model-len 256 --gpu-mem 0.8 \
  --json benchmarks/qwen_a_p/logs/e2e_full_eager.json

# Profile + Chrome trace
A2P_A_WARPS=4 ../venv/bin/python benchmarks/qwen_a_p/profile_qwen_ap.py \
  --mode ap --a2p --graph --tokens 3 \
  --json benchmarks/qwen_a_p/logs/profile_full_graph.json \
  --trace benchmarks/qwen_a_p/logs/trace_full_graph.json
```

Open a trace with `chrome://tracing` or Perfetto.

## Files

| file | purpose |
|---|---|
| `bench_a_p_ops.py` | operator microbench; CUDA-event wall includes CPU dispatch |
| `bench_e2e_qwen.py` | Qwen prefill/decode A/B; saves token IDs |
| `profile_qwen_ap.py` | torch.profiler summary + Chrome trace |
| `RESULTS.md` | full implementation, tuning history, P analysis |
| `logs/` | raw JSON, logs, profiles, Chrome traces |

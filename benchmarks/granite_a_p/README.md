# Granite-3.0-1B-A400M A/P/KV benchmarks

Full path:

```text
A  : QKV(cuBLAS) + RoPE + KV write(one kernel) + FlashAttention + O(cuBLAS)
A2P: residual + post-attention RMSNorm + gate/top-k/dispatch
P  : padded expert bmm + silu_mul(one kernel) + output bmm
P2A: combine + residual + next RMSNorm
```

Flags:

```bash
NANOVLLM_MOE_A2P=1    # A2P/P2A + padded expert
NANOVLLM_A_FUSED=1    # A: RoPE + KV write
NANOVLLM_A_KV_FUSED=1 # default 1
NANOVLLM_P_FUSED=1    # P: expert silu_mul
A2P_A_WARPS=4
```

Granite's baseline MoE has a host `.tolist()`, so **baseline cannot use CUDA Graph**.
Graph numbers below use A2P-only as the graph reference; the full path adds A and P.

## Results (2 prompts / 40 prompt tokens / 64 decode, 10-repeat median)

| mode | prefill ms | decode step ms |
|---|---:|---:|
| A2P-only graph | 26.28 | 7.662 |
| A2P + A (no KV) | 25.11 | 7.049 |
| **A2P + A + KV** | **17.93** | **6.919** |
| A2P + P | 20.03 | 6.883 |
| A2P + A + P (run 1) | 18.36 | 7.566 |
| A2P + A + P (run 2) | 20.59 | 6.815 |

Eager, 2 prompts / 64 decode / 5 repeats:

| mode | prefill ms | decode step ms |
|---|---:|---:|
| baseline (3 repeats) | 174.49 | 102.74 |
| A2P-only (3 repeats) | 29.12 | 18.52 |
| A2P + A (3 repeats) | 16.83 | 14.52 |
| **A2P + A + P** | **14.90** | **12.20** |

A is the clear win, mostly from folding KV write into RoPE. P is numerically exact
but performance is mixed because expert bmm weight/padding traffic dominates.
Full output tokens equal the A2P path exactly; A2P vs baseline matches the first
46/63 tokens and then diverges from BF16 accumulation, as documented in the
existing A2P report.

Full write-up: [`RESULTS.md`](RESULTS.md). Code: `d874311` on `feat/granite-a2p-p2a`.

## Commands

```bash
cd nano-vllm
export PATH=/home/yaojun/workspace/venv-vllm/bin:$PATH

# 69 tests
../venv/bin/python -m pytest -q tests/test_a2p_p2a_ops.py

# A2P-only graph reference
../venv/bin/python benchmarks/granite_moe/bench_e2e_granite.py \
  --fused --graph --num-prompts 2 --decode-tokens 64 --repeats 10 \
  --max-model-len 256 --gpu-mem 0.8

# Full A+P graph
../venv/bin/python benchmarks/granite_moe/bench_e2e_granite.py \
  --fused --a --p --graph --num-prompts 2 --decode-tokens 64 --repeats 10 \
  --max-model-len 256 --gpu-mem 0.8

# Profile + trace
../venv/bin/python benchmarks/granite_moe/profile_granite_ap.py \
  --fused --a --p --graph --tokens 3 \
  --json benchmarks/granite_moe/logs/profile_full_graph.json \
  --trace benchmarks/granite_moe/logs/trace_full_graph.json
```

Logs: `../granite_moe/logs/`.

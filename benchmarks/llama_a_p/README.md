# Llama-3.2-1B-Instruct A/P/KV benchmarks

Full path:

```text
A  : QKV(cuBLAS) + RoPE + KV write(one kernel) + FlashAttention + O(cuBLAS)
A2P: residual + post-attention RMSNorm
P  : gate/up(cuBLAS) + silu_mul(one kernel) + down(cuBLAS)
P2A: residual + next RMSNorm
```

Llama has no q/k RMSNorm, head_dim=64, and uses Llama-3 RoPE scaling. The
scaling lives in the cos/sin cache, so the same `rope_kv` kernel works.

Flags:

```bash
NANOVLLM_A_FUSED=1
NANOVLLM_A_KV_FUSED=1
NANOVLLM_P_FUSED=0   # recommended off: compiled SiluAndMul rounds differently
NANOVLLM_CUDA_A2P=1
A2P_A_WARPS=4
```

## Results (2 prompts / 92 prompt tokens / 64 decode, 10-repeat median)

| mode | prefill ms | decode step ms |
|---|---:|---:|
| baseline | 17.33 | 7.980 |
| A + KV | 12.33 | 6.892 |
| P only | 14.15 | 6.919 |
| A2P/P2A only | 13.54 | 6.840 |
| A + KV + A2P | 11.97 | 6.887 |
| **A + P + KV + A2P** | **12.29** | **6.881** |

Eager, 2 prompts / 32 decode / 5 repeats:

| mode | prefill ms | decode step ms |
|---|---:|---:|
| baseline | 14.84 | 15.95 |
| A + KV | 13.54 | 11.92 |
| A2P/P2A only | 11.23 | 11.49 |
| **A + P + KV + A2P** | **11.61** | **7.33** |

A and A2P are token-exact vs baseline. P's custom activation matches eager
`F.silu(g)*up`, but the Llama baseline uses compiled `SiluAndMul`, whose bf16
rounding differs; the full path diverges at token 13 on one prompt. Keep P
optional and off for strict token parity.

Full write-up: [`RESULTS.md`](RESULTS.md). Code: `047498b` on `feat/granite-a2p-p2a`.

## Commands

```bash
cd nano-vllm
export PATH=/home/yaojun/workspace/venv-vllm/bin:$PATH

# 69 tests
../venv/bin/python -m pytest -q tests/test_a2p_p2a_ops.py

# Full path, graph
../venv/bin/python benchmarks/llama_a_p/bench_e2e_llama.py \
  --mode ap --a2p --graph --num-prompts 2 --decode-tokens 64 --repeats 10 \
  --max-model-len 256 --gpu-mem 0.8

# Profile + trace
A2P_A_WARPS=4 ../venv/bin/python benchmarks/llama_a_p/profile_llama_ap.py \
  --mode ap --a2p --graph --tokens 3 \
  --json benchmarks/llama_a_p/logs/profile_full_graph.json \
  --trace benchmarks/llama_a_p/logs/trace_full_graph.json
```

Logs: `benchmarks/llama_a_p/logs/`.

# Qwen3-1.7B A/P fusion benchmarks

A: `qk_norm_rope` — per-head q/k RMSNorm + RoPE in one in-place kernel.
P: `silu_mul` — vectorised `silu(gate) * up`; gate/up and down remain cuBLAS.

Flags:

```bash
NANOVLLM_A_FUSED=1   # A path
NANOVLLM_P_FUSED=1   # P path
A2P_A_WARPS=4        # A kernel: warps per CTA (1/2/4/8)
```

## Results (Qwen3-1.7B, 3060 Ti, BF16)

CUDA Graph, 2 prompts / 38 prompt tokens / 64 decode, 5 repeats median:

| mode | prefill ms | decode step ms |
|---|---:|---:|
| baseline | 37.50 | 9.339 |
| A | **23.55** | 9.257 |
| P | 31.54 | 9.467 |
| A+P | **22.37** | 9.309 |

`prefill` in nano-vllm runs eager (`is_prefill` bypasses the decode CUDA graph),
so A's gain is mostly fewer Python/Triton launches per layer. Decode is already
graph-captured, so A only saves its GPU kernel time (about 2 us/layer). P is
neutral: the MLP is dominated by 75.5 MB/token of weights, while the activation
is 12 KB at T=1 and 456 KB at T=38.

Full write-up: [`RESULTS.md`](RESULTS.md).

## Commands

```bash
cd nano-vllm
export PATH=/home/yaojun/workspace/venv-vllm/bin:$PATH

# Unit tests (52 total)
../venv/bin/python -m pytest -q tests/test_a2p_p2a_ops.py

# End-to-end, graph: baseline / A / P / A+P
for m in baseline a p ap; do
  ../venv/bin/python benchmarks/qwen_a_p/bench_e2e_qwen.py \
    --mode $m --graph --num-prompts 2 --decode-tokens 64 --repeats 5 \
    --max-model-len 256 --gpu-mem 0.8 \
    --json benchmarks/qwen_a_p/logs/e2e_${m}_graph.json
done

# Kernel profile + Chrome trace
A2P_A_WARPS=4 ../venv/bin/python benchmarks/qwen_a_p/profile_qwen_ap.py \
  --mode ap --graph --tokens 3 \
  --json benchmarks/qwen_a_p/logs/profile_ap_graph.json \
  --trace benchmarks/qwen_a_p/logs/trace_ap_graph.json
```

Open a trace with `chrome://tracing` or Perfetto.

## Files

| file | purpose |
|---|---|
| `bench_a_p_ops.py` | operator microbench; CUDA-event wall includes CPU dispatch, use profile for GPU time |
| `bench_e2e_qwen.py` | Qwen prefill/decode A/B; saves token IDs for parity checks |
| `profile_qwen_ap.py` | one short generate under torch.profiler; top kernels + trace |
| `logs/` | raw JSON, logs, profiles, Chrome traces |

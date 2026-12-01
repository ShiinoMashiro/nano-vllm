"""Profile one short Qwen generate with A/P flags; export a Chrome trace.

Usage:
  python benchmarks/llama_a_p/profile_qwen_ap.py --mode a --graph --json logs/profile_a_graph.json
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="/home/yaojun/huggingface/Llama-3.2-1B-Instruct")
parser.add_argument("--mode", choices=["baseline", "a", "p", "ap"], default="baseline")
parser.add_argument("--graph", action="store_true")
parser.add_argument("--a2p", action="store_true", help="also enable dense A2P/P2A add+RMSNorm")
parser.add_argument("--tokens", type=int, default=3)
parser.add_argument("--json", default="")
parser.add_argument("--trace", default="")
args = parser.parse_args()

os.environ["NANOVLLM_A_FUSED"] = "1" if args.mode in ("a", "ap") else "0"
os.environ["NANOVLLM_P_FUSED"] = "1" if args.mode in ("p", "ap") else "0"
os.environ["NANOVLLM_CUDA_A2P"] = "1" if args.a2p else "0"

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from nanovllm import LLM, SamplingParams  # noqa: E402


def main():
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "What is 2+2? Answer briefly."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    input_ids = [tok(prompt, add_special_tokens=False)["input_ids"]]
    llm = LLM(
        args.model,
        enforce_eager=not args.graph,
        tensor_parallel_size=1,
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=4,
        gpu_memory_utilization=0.8,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
    for _ in range(3):
        llm.generate(input_ids, sp, use_tqdm=False)
    torch.cuda.synchronize()

    sp = SamplingParams(temperature=0.0, max_tokens=args.tokens, ignore_eos=True)
    trace_path = args.trace
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        llm.generate(input_ids, sp, use_tqdm=False)
        torch.cuda.synchronize()

    rows = []
    total_cuda = 0.0
    for evt in prof.key_averages():
        cuda_us = getattr(evt, "self_device_time_total", 0.0)
        if cuda_us <= 0:
            continue
        total_cuda += cuda_us
        rows.append({
            "name": evt.key,
            "count": evt.count,
            "cuda_us": cuda_us,
            "cpu_us": evt.self_cpu_time_total,
        })
    rows.sort(key=lambda r: r["cuda_us"], reverse=True)
    print(f"mode={args.mode} graph={args.graph} total_cuda_us={total_cuda:.1f}")
    for r in rows[:25]:
        print(f"{r['cuda_us']:10.1f} us  x{r['count']:4d}  {r['name'][:100]}")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "mode": args.mode, "graph": args.graph, "tokens": args.tokens,
            "total_cuda_us": total_cuda, "kernels": rows,
        }, indent=2))
    if trace_path:
        out = Path(trace_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(out))
        print("trace", out)


if __name__ == "__main__":
    main()

"""Profile Granite full path (A2P/P2A + optional A/P) and export a Chrome trace.

Example:
  python benchmarks/granite_moe/profile_granite_ap.py \
    --fused --a --p --graph --tokens 3 ... --trace .../granite_full.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="/home/yaojun/huggingface/granite-3.0-1b-a400m-instruct")
parser.add_argument("--fused", action="store_true", help="A2P/P2A path")
parser.add_argument("--a", action="store_true", help="A: RoPE + KV write")
parser.add_argument("--p", action="store_true", help="P: silu_mul on experts")
parser.add_argument("--graph", action="store_true")
parser.add_argument("--tokens", type=int, default=3)
parser.add_argument("--json", default="")
parser.add_argument("--trace", default="")
args = parser.parse_args()

os.environ["NANOVLLM_MOE_A2P"] = "1" if args.fused else "0"
os.environ["NANOVLLM_A_FUSED"] = "1" if args.a else "0"
os.environ["NANOVLLM_A_KV_FUSED"] = "1"
os.environ["NANOVLLM_P_FUSED"] = "1" if args.p else "0"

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
        max_num_batched_tokens=128,
        max_num_seqs=4,
        gpu_memory_utilization=0.8,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
    for _ in range(3):
        llm.generate(input_ids, sp, use_tqdm=False)
    torch.cuda.synchronize()

    sp = SamplingParams(temperature=0.0, max_tokens=args.tokens, ignore_eos=True)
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
        rows.append({"name": evt.key, "count": evt.count, "cuda_us": cuda_us,
                     "cpu_us": evt.self_cpu_time_total})
    rows.sort(key=lambda r: r["cuda_us"], reverse=True)
    print(f"fused={args.fused} a={args.a} p={args.p} graph={args.graph} "
          f"total_cuda_us={total_cuda:.1f}")
    for r in rows[:25]:
        print(f"{r['cuda_us']:10.1f} us  x{r['count']:4d}  {r['name'][:100]}")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "fused": args.fused, "a": args.a, "p": args.p, "graph": args.graph,
            "tokens": args.tokens, "total_cuda_us": total_cuda, "kernels": rows,
        }, indent=2))
    if args.trace:
        out = Path(args.trace)
        out.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(out))
        print("trace", out)


if __name__ == "__main__":
    main()

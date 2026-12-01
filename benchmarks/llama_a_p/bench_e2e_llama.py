"""Llama-3.2-1B-Instruct end-to-end A/B for the A/P fusion flags.

Examples:
  python benchmarks/llama_a_p/bench_e2e_llama.py --mode baseline --graph
  python benchmarks/llama_a_p/bench_e2e_llama.py --mode fused --graph
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="/home/yaojun/huggingface/Llama-3.2-1B-Instruct")
parser.add_argument("--mode", choices=["baseline", "a", "p", "ap"], default="baseline")
parser.add_argument("--graph", action="store_true", help="enable CUDA graph (enforce_eager=False)")
parser.add_argument("--decode-tokens", type=int, default=64)
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--num-prompts", type=int, default=2)
parser.add_argument("--max-model-len", type=int, default=256)
parser.add_argument("--max-batched-tokens", type=int, default=512)
parser.add_argument("--gpu-mem", type=float, default=0.8)
parser.add_argument("--a-warps", type=int, default=4, choices=[1, 2, 4, 8])
parser.add_argument("--no-a-kv", action="store_true", help="disable fused KV write in the A kernel")
parser.add_argument("--a2p", action="store_true", help="use the dense A2P/P2A add+RMSNorm kernel")
parser.add_argument("--json", default="")
args = parser.parse_args()

os.environ["NANOVLLM_A_FUSED"] = "1" if args.mode in ("a", "ap") else "0"
os.environ["NANOVLLM_P_FUSED"] = "1" if args.mode in ("p", "ap") else "0"
os.environ["A2P_A_WARPS"] = str(args.a_warps)
os.environ["NANOVLLM_A_KV_FUSED"] = "0" if args.no_a_kv else "1"
os.environ["NANOVLLM_CUDA_A2P"] = "1" if args.a2p else "0"

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from nanovllm import LLM, SamplingParams  # noqa: E402


def timed_generate(llm, input_ids_list, max_tokens, ignore_eos):
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=ignore_eos)
    t0 = time.perf_counter()
    out = llm.generate(input_ids_list, sp, use_tqdm=False)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, [o["token_ids"] for o in out]


def main():
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    questions = [
        "What is 2+2? Answer briefly.",
        "Name three programming languages and their main use. Answer briefly.",
        "What is the capital of France? Answer with one word.",
        "Explain what a GPU does in one sentence.",
    ]
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": questions[i % len(questions)]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for i in range(args.num_prompts)
    ]
    input_ids_list = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    total_prompt_tokens = sum(len(ids) for ids in input_ids_list)
    print(
        f"mode={args.mode} graph={args.graph} prompts={args.num_prompts} "
        f"prompt_tokens={total_prompt_tokens} a2p={args.a2p} a_kv={not args.no_a_kv}"
    )

    llm = LLM(
        args.model,
        enforce_eager=not args.graph,
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_batched_tokens,
        max_num_seqs=max(4, args.num_prompts),
        gpu_memory_utilization=args.gpu_mem,
    )

    for _ in range(2):
        timed_generate(llm, input_ids_list, 8, ignore_eos=True)
    torch.cuda.synchronize()

    prefills, decodes, outputs = [], [], []
    for _ in range(args.repeats):
        t_pre, _ = timed_generate(llm, input_ids_list, 1, ignore_eos=False)
        t_tot, ids = timed_generate(llm, input_ids_list, args.decode_tokens + 1, ignore_eos=True)
        prefills.append(t_pre)
        decodes.append((t_tot - t_pre) / args.decode_tokens)
        outputs.append(ids)

    result = {
        "mode": args.mode,
        "graph": args.graph,
        "a2p": args.a2p,
        "a_kv": not args.no_a_kv,
        "model": args.model,
        "num_prompts": args.num_prompts,
        "prompt_tokens": total_prompt_tokens,
        "decode_tokens": args.decode_tokens,
        "prefill_ms_median": statistics.median(prefills) * 1e3,
        "prefill_ms_all": [t * 1e3 for t in prefills],
        "decode_step_ms_median": statistics.median(decodes) * 1e3,
        "decode_step_ms_all": [t * 1e3 for t in decodes],
        "decode_per_token_ms_median": statistics.median(decodes) * 1e3 / args.num_prompts,
        "tokens": outputs[0],
        "tokens_text": tok.decode(outputs[0][0]),
        "peak_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,
        "num_kvcache_blocks": llm.model_runner.config.num_kvcache_blocks,
    }
    print(json.dumps({k: v for k, v in result.items() if not k.startswith("tokens")}, indent=2))
    print("first tokens:", outputs[0][0][:32])
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
        print(f"saved {out}")


if __name__ == "__main__":
    main()

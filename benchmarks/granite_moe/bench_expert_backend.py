import argparse
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["NANOVLLM_MOE_A2P"] = "1"

import torch  # noqa: E402
from nanovllm import LLM  # noqa: E402
from a2p_p2a.moe_ops import a2p_moe  # noqa: E402


def bench(fn, warmup=10, iters=30, repeats=3):
    def once():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters * 1000.0
    return statistics.median(once() for _ in range(repeats))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/home/yaojun/huggingface/granite-3.0-1b-a400m-instruct")
    parser.add_argument("--tokens", type=str, default="1,4,8,16,64")
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    H, E, K = 1024, 32, 8
    x_scale, eps = 0.22, 1e-6
    llm = LLM(
        args.model,
        enforce_eager=True,
        tensor_parallel_size=1,
        max_model_len=256,
        max_num_batched_tokens=64,
        max_num_seqs=2,
        gpu_memory_utilization=0.9,
    )
    moe = llm.model_runner.model.model.layers[0].block_sparse_moe
    results = []
    print(f"{'T':>4} {'loop us':>10} {'padded us':>10} {'speedup':>8} {'maxdiff':>10}")
    with torch.inference_mode():
        for T in [int(t) for t in args.tokens.split(",")]:
            g = torch.Generator(device="cuda").manual_seed(T)
            x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, generator=g)
            residual = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, generator=g)
            norm_w = torch.randn(H, device="cuda", dtype=torch.bfloat16, generator=g)
            gate_w = torch.randn(E, H, device="cuda", dtype=torch.bfloat16, generator=g)
            _, _, plan = a2p_moe(x, residual, norm_w, gate_w, K, x_scale=x_scale, eps=eps)
            out_loop = moe.experts_forward_plan(plan)
            out_pad = moe.experts_forward_padded(plan)
            maxdiff = (out_loop.float() - out_pad.float()).abs().max().item()
            t_loop = bench(lambda: moe.experts_forward_plan(plan))
            t_pad = bench(lambda: moe.experts_forward_padded(plan))
            print(f"{T:>4} {t_loop:>10.1f} {t_pad:>10.1f} {t_loop/t_pad:>7.2f}x {maxdiff:>10.4g}")
            results.append(dict(tokens=T, loop_us=t_loop, padded_us=t_pad,
                                speedup=t_loop / t_pad, max_abs_diff=maxdiff))
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2))
        print("saved", out)


if __name__ == "__main__":
    main()

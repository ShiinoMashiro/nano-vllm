"""Operator-level A/P benchmark for Qwen3-1.7B shapes.

A baseline: Qwen3's compiled RMSNorm(q/k) + compiled RoPE.
A fused:    a2p_p2a.a_p_ops.qk_norm_rope (in place, one kernel).

P baseline: gate_up linear -> compiled SiluAndMul -> down linear.
P fused:    gate_up linear -> vectorised silu_mul kernel -> down linear.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from a2p_p2a.a_p_ops import qk_norm_rope, silu_mul
from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.rotary_embedding import RotaryEmbedding

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="cuda")
parser.add_argument("--iters", type=int, default=100)
parser.add_argument("--warmup", type=int, default=10)
parser.add_argument("--rows", default="1,4,16,64,128,500,1024")
parser.add_argument("--json", default="")
args = parser.parse_args()

torch.manual_seed(0)
torch.set_default_dtype(torch.bfloat16)
device = args.device
rows = [int(x) for x in args.rows.split(",")]

H = 2048
I = 6144
HQ = 16
HK = 8
D = 128
EPS = 1e-6


def time_fn(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)  # us
    return {
        "median_us": statistics.median(times),
        "mean_us": statistics.fmean(times),
        "min_us": min(times),
    }


def bench_a(T):
    q = torch.randn(T, HQ, D, device=device, dtype=torch.bfloat16)
    k = torch.randn(T, HK, D, device=device, dtype=torch.bfloat16)
    q_norm = RMSNorm(D, eps=EPS).to(device)
    k_norm = RMSNorm(D, eps=EPS).to(device)
    rope = RotaryEmbedding(D, D, 4096, 1e6).to(device)
    pos = torch.arange(T, device=device, dtype=torch.int64)

    def baseline():
        qq = q_norm(q)
        kk = k_norm(k)
        return rope(pos, qq, kk)

    def fused():
        qk_norm_rope(q, k, q_norm.weight, k_norm.weight, rope.cos_sin_cache, pos, EPS)

    # correct before timing
    q0, k0 = q.clone(), k.clone()
    bq, bk = baseline()
    q.copy_(q0)
    k.copy_(k0)
    fused()
    max_diff = max((q.float() - bq.float()).abs().max().item(),
                   (k.float() - bk.float()).abs().max().item())
    q.copy_(q0)
    k.copy_(k0)

    b = time_fn(baseline, args.warmup, args.iters)
    f = time_fn(fused, args.warmup, args.iters)
    return {
        "T": T,
        "baseline": b,
        "fused": f,
        "speedup": b["median_us"] / f["median_us"],
        "max_diff": max_diff,
    }


def bench_p(T):
    x = torch.randn(T, H, device=device, dtype=torch.bfloat16)
    w_gate_up = torch.randn(2 * I, H, device=device, dtype=torch.bfloat16)
    w_down = torch.randn(H, I, device=device, dtype=torch.bfloat16)
    act = SiluAndMul().to(device)

    def baseline():
        gate_up = F.linear(x, w_gate_up)
        h = act(gate_up)
        return F.linear(h, w_down)

    def fused():
        gate_up = F.linear(x, w_gate_up)
        h = silu_mul(gate_up)
        return F.linear(h, w_down)

    gate_up = F.linear(x, w_gate_up)
    g, u = gate_up.chunk(2, -1)
    ref = F.silu(g.float()) * u.float()
    out = silu_mul(gate_up)
    max_diff = (out.float() - ref).abs().max().item()

    b = time_fn(baseline, args.warmup, args.iters)
    f = time_fn(fused, args.warmup, args.iters)

    def base_act():
        act(gate_up)

    def fused_act():
        silu_mul(gate_up)

    ba = time_fn(base_act, args.warmup, args.iters)
    fa = time_fn(fused_act, args.warmup, args.iters)
    return {
        "T": T,
        "baseline": b,
        "fused": f,
        "speedup": b["median_us"] / f["median_us"],
        "act_baseline_us": ba["median_us"],
        "act_fused_us": fa["median_us"],
        "act_speedup": ba["median_us"] / fa["median_us"],
        "max_diff": max_diff,
    }


def main():
    results = {"a": [], "p": []}
    for T in rows:
        a = bench_a(T)
        p = bench_p(T)
        results["a"].append(a)
        results["p"].append(p)
        print(f"T={T:4d} A {a['baseline']['median_us']:8.2f} -> {a['fused']['median_us']:8.2f} us "
              f"({a['speedup']:.2f}x, diff={a['max_diff']:.2e})")
        print(f"       P {p['baseline']['median_us']:8.2f} -> {p['fused']['median_us']:8.2f} us "
              f"({p['speedup']:.2f}x), act {p['act_baseline_us']:6.2f} -> "
              f"{p['act_fused_us']:6.2f} us ({p['act_speedup']:.2f}x)")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w") as fp:
            json.dump(results, fp, indent=2)
        print("wrote", args.json)


if __name__ == "__main__":
    main()

import argparse
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from a2p_p2a.moe_ops import a2p_moe, p2a_moe  # noqa: E402
from a2p_p2a.reference import ref_a2p_moe  # noqa: E402


def p2a_serial_vec(expert_out, plan, residual, next_norm_w, x_scale, eps):
    tokens, hidden = residual.shape
    topk = plan.token_slot_map.shape[1]
    idx = plan.token_slot_map.reshape(-1).to(torch.int64)
    g = expert_out[idx].view(tokens, topk, hidden).float()
    acc = (g * plan.topk_weights.float().unsqueeze(-1)).sum(dim=1)
    s = residual.float() + acc * x_scale
    normed = s * torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * next_norm_w.float()).to(residual.dtype), s.to(residual.dtype)


def make_inputs(T, H=1024, E=32, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, generator=g)
    residual = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, generator=g)
    norm_w = torch.randn(H, device="cuda", dtype=torch.bfloat16, generator=g)
    gate_w = torch.randn(E, H, device="cuda", dtype=torch.bfloat16, generator=g)
    return x, residual, norm_w, gate_w


def profile_one(T, iters, trace_dir):
    K, E, H = 8, 32, 1024
    x, residual, norm_w, gate_w = make_inputs(T, H, E)
    x_scale, eps = 0.22, 1e-6
    normed, res, plan = a2p_moe(x, residual, norm_w, gate_w, K, x_scale=x_scale, eps=eps)
    rnormed, rres, rplan = ref_a2p_moe(x, residual, norm_w, gate_w, K, x_scale=x_scale, eps=eps)
    expert_out = torch.randn(T * K, H, device="cuda", dtype=torch.bfloat16)

    # Warmup (compile + allocator + kernel caches).
    for _ in range(10):
        a2p_moe(x, residual, norm_w, gate_w, K, x_scale=x_scale, eps=eps)
        p2a_moe(expert_out, plan, res, norm_w, x_scale=x_scale, eps=eps)
        ref_a2p_moe(x, residual, norm_w, gate_w, K, x_scale=x_scale, eps=eps)
        p2a_serial_vec(expert_out, plan, res, norm_w, x_scale, eps)
    torch.cuda.synchronize()

    trace_path = trace_dir / f"moe_a2p_p2a_T{T}.json"
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=False, profile_memory=False, with_stack=False) as prof:
        with record_function("A2P_fused"):
            for _ in range(iters):
                a2p_moe(x, residual, norm_w, gate_w, K, x_scale=x_scale, eps=eps)
        with record_function("P2A_fused"):
            for _ in range(iters):
                p2a_moe(expert_out, plan, res, norm_w, x_scale=x_scale, eps=eps)
        with record_function("A2P_serial"):
            for _ in range(iters):
                ref_a2p_moe(x, residual, norm_w, gate_w, K, x_scale=x_scale, eps=eps)
        with record_function("P2A_serial"):
            for _ in range(iters):
                p2a_serial_vec(expert_out, plan, res, norm_w, x_scale, eps)
    torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))

    print(f"\n===== T={T} =====")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))
    print("trace:", trace_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=str, default="1,16,128,512")
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--trace-dir", default=str(ROOT / "traces"))
    args = parser.parse_args()
    trace_dir = Path(args.trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)
    for T in [int(t) for t in args.tokens.split(",")]:
        profile_one(T, args.iters, trace_dir)


if __name__ == "__main__":
    main()

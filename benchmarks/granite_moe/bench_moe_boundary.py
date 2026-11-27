import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from a2p_p2a.moe_ops import a2p_moe, p2a_moe  # noqa: E402
from a2p_p2a.reference import ref_a2p_moe, ref_p2a_moe  # noqa: E402


def p2a_serial_vec(expert_out, plan, residual, next_norm_w, x_scale, eps):
    """Vectorized PyTorch P2A baseline (gather + weighted sum + norm)."""
    tokens, hidden = residual.shape
    topk = plan.token_slot_map.shape[1]
    idx = plan.token_slot_map.reshape(-1).to(torch.int64)
    g = expert_out[idx].view(tokens, topk, hidden).float()
    acc = (g * plan.topk_weights.float().unsqueeze(-1)).sum(dim=1)
    s = residual.float() + acc * x_scale
    normed = s * torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * next_norm_w.float()).to(residual.dtype), s.to(residual.dtype)


def bench(fn, warmup, iters, repeats=3):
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

    return sorted(once() for _ in range(repeats))[repeats // 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--experts", type=int, default=32)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--tokens", type=str, default="1,16,64,128,512,1024")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    torch.manual_seed(0)
    H, E, K = args.hidden, args.experts, args.topk
    x_scale = 0.22
    eps = 1e-6
    results = []
    print(f"hidden={H} experts={E} topk={K} device={torch.cuda.get_device_name(0)}")
    print(f"{'T':>6} {'A2P fused':>11} {'A2P serial':>11} {'spd':>7} "
          f"{'P2A fused':>11} {'P2A serial':>11} {'spd':>7} {'id match':>9}")

    with torch.inference_mode():
        for T in [int(t) for t in args.tokens.split(",")]:
            x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
            residual = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
            norm_w = torch.randn(H, device="cuda", dtype=torch.bfloat16)
            gate_w = torch.randn(E, H, device="cuda", dtype=torch.bfloat16)

            normed, res, plan = a2p_moe(x, residual, norm_w, gate_w, K, x_scale=x_scale, eps=eps)
            rn, rr, rplan = ref_a2p_moe(x, residual, norm_w, gate_w, K, x_scale=x_scale, eps=eps)
            max_diff = (normed.float() - rn.float()).abs().max().item()
            res_diff = (res.float() - rr.float()).abs().max().item()
            id_match = (plan.topk_ids == rplan.topk_ids).float().mean().item()

            expert_out = torch.randn(T * K, H, device="cuda", dtype=torch.bfloat16)
            pn, pr = p2a_moe(expert_out, plan, res, norm_w, x_scale=x_scale, eps=eps)
            rpn, rpr = ref_p2a_moe(expert_out, plan, res, norm_w, x_scale=x_scale, eps=eps)
            p2a_diff = (pn.float() - rpn.float()).abs().max().item()

            t_a2p = bench(lambda: a2p_moe(x, residual, norm_w, gate_w, K, x_scale=x_scale, eps=eps),
                          args.warmup, args.iters)
            t_a2p_ref = bench(lambda: ref_a2p_moe(x, residual, norm_w, gate_w, K, x_scale=x_scale, eps=eps),
                              args.warmup, args.iters)
            t_p2a = bench(lambda: p2a_moe(expert_out, plan, res, norm_w, x_scale=x_scale, eps=eps),
                          args.warmup, args.iters)
            t_p2a_ref = bench(lambda: p2a_serial_vec(expert_out, plan, res, norm_w, x_scale, eps),
                              args.warmup, args.iters)

            print(f"{T:>6} {t_a2p:>11.2f} {t_a2p_ref:>11.2f} {t_a2p_ref/t_a2p:>7.2f} "
                  f"{t_p2a:>11.2f} {t_p2a_ref:>11.2f} {t_p2a_ref/t_p2a:>7.2f} {id_match:>9.4f}")
            results.append(dict(
                tokens=T, hidden=H, experts=E, topk=K,
                a2p_fused_us=t_a2p, a2p_serial_us=t_a2p_ref, a2p_speedup=t_a2p_ref / t_a2p,
                p2a_fused_us=t_p2a, p2a_serial_us=t_p2a_ref, p2a_speedup=t_p2a_ref / t_p2a,
                p2a_ref_python_us=t_p2a_ref,
                norm_max_diff=max_diff, residual_max_diff=res_diff,
                p2a_norm_max_diff=p2a_diff, topk_id_match=id_match,
            ))

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2))
        print(f"saved {out}")


if __name__ == "__main__":
    main()

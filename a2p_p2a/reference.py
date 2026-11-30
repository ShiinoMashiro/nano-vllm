from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class RefPlan:
    topk_ids: torch.Tensor          # [T, K]
    topk_weights: torch.Tensor      # [T, K] float32
    expert_offsets: torch.Tensor    # [E+1] int64
    token_slot_map: torch.Tensor    # [T, K] int64
    sorted_token_ids: torch.Tensor  # [T*K]
    sorted_weights: torch.Tensor    # [T*K] float32
    expert_input: torch.Tensor      # [T*K, H]


def ref_add_rmsnorm(x, residual, weight, eps, x_scale=1.0):
    s = residual.float() + x.float() * x_scale
    normed = s * torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * weight.float()).to(x.dtype), s.to(x.dtype)


def ref_a2p_moe(x, residual, norm_w, gate_w, topk, x_scale=1.0, eps=1e-6):
    """PyTorch reference for MoE A2P (no validity mask)."""
    num_experts = gate_w.shape[0]
    tokens = x.shape[0]
    s = residual.float() + x.float() * x_scale
    normed_f = s * torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps) * norm_w.float()
    normed = normed_f.to(x.dtype)

    logits = normed.float() @ gate_w.float().T
    topk_logits, topk_ids = torch.topk(logits, topk, dim=-1)
    topk_weights = torch.softmax(topk_logits, dim=-1)

    flat_ids = topk_ids.flatten()
    order = torch.argsort(flat_ids, stable=True)
    sorted_ids = flat_ids[order]
    token_idx = torch.div(order, topk, rounding_mode="trunc")
    sorted_weights = topk_weights.flatten()[order]
    counts = torch.bincount(sorted_ids, minlength=num_experts)
    expert_offsets = torch.cat(
        [counts.new_zeros(1), counts.cumsum(0)]
    )
    token_slot_map = torch.empty(tokens, topk, dtype=torch.int64, device=x.device)
    token_slot_map.flatten()[order] = torch.arange(tokens * topk, device=x.device)
    expert_input = normed[token_idx]

    plan = RefPlan(
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        expert_offsets=expert_offsets,
        token_slot_map=token_slot_map,
        sorted_token_ids=token_idx,
        sorted_weights=sorted_weights,
        expert_input=expert_input,
    )
    return normed, s.to(x.dtype), plan


def ref_p2a_moe(expert_out, plan, residual, next_norm_w, x_scale=1.0, eps=1e-6, shared_out=None):
    """PyTorch reference for MoE P2A using a plan (kernel or reference plan)."""
    tokens, hidden = residual.shape
    topk = plan.token_slot_map.shape[1]
    acc = torch.zeros(tokens, hidden, dtype=torch.float32, device=residual.device)
    for k in range(topk):
        slot = plan.token_slot_map[:, k].to(torch.int64)
        mask = slot >= 0
        if mask.any():
            acc[mask] += (
                plan.topk_weights[mask, k].float().unsqueeze(-1)
                * expert_out[slot[mask]].float()
            )
    if shared_out is not None:
        acc += shared_out.float()
    s = residual.float() + acc * x_scale
    normed = s * torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * next_norm_w.float()).to(residual.dtype), s.to(residual.dtype)


def ref_expert_forward(expert_input, plan, input_weight, output_weight, intermediate_size):
    """Reference per-expert GEMM in expert-major order (no shared expert)."""
    offsets = plan.expert_offsets.tolist()
    out = torch.empty_like(expert_input)
    for e in range(input_weight.shape[0]):
        start, end = offsets[e], offsets[e + 1]
        if end <= start:
            continue
        h = F.linear(expert_input[start:end], input_weight[e])
        h = F.silu(h[..., :intermediate_size]) * h[..., intermediate_size:]
        out[start:end] = F.linear(h, output_weight[e])
    return out


def ref_qk_norm_rope(q, k, q_weight, k_weight, cos_sin_cache, positions, eps=1e-6):
    """Eager reference for Qwen-style q/k per-head RMSNorm + RoPE.

    Mirrors the baseline op order (bf16 round after norm and after the norm
    weight) so the fused kernel can be checked bit-exactly.
    """
    def norm(x, w):
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        y = (xf * torch.rsqrt(var + eps)).to(x.dtype).mul_(w)
        return y

    def rope(x, cos, sin):
        x1, x2 = torch.chunk(x.float(), 2, dim=-1)
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin
        return torch.cat((y1, y2), dim=-1).to(x.dtype)

    cos_sin = cos_sin_cache[positions.long()]
    cos, sin = cos_sin.chunk(2, dim=-1)
    return rope(norm(q, q_weight), cos, sin), rope(norm(k, k_weight), cos, sin)


def ref_silu_mul(gate_up):
    gate, up = gate_up.chunk(2, dim=-1)
    return (torch.nn.functional.silu(gate.float()) * up.float()).to(gate_up.dtype)

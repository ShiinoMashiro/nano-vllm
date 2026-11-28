import os
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from .dense_ops import _ensure_ninja, a2p_dense

ROOT = Path(__file__).resolve().parent
BUILD_DIR = ROOT / "build"
BUILD_DIR.mkdir(parents=True, exist_ok=True)


def _build():
    _ensure_ninja()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")
    return load(
        name="a2p_p2a_moe_cuda",
        sources=[str(ROOT / "csrc" / "moe_boundary.cu")],
        build_directory=str(BUILD_DIR),
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=os.environ.get("A2P_P2A_VERBOSE", "0") == "1",
    )


_ext = _build()


@dataclass
class MoEPlan:
    topk_ids: torch.Tensor          # [T, K] int32
    topk_weights: torch.Tensor      # [T, K] float32
    expert_offsets: torch.Tensor    # [E+1] int32
    num_tokens_per_expert: torch.Tensor  # [E] int32
    token_slot_map: torch.Tensor    # [T, K] int32
    sorted_token_ids: torch.Tensor  # [T*K] int32
    sorted_expert_ids: torch.Tensor # [T*K] int32
    sorted_weights: torch.Tensor    # [T*K] float32
    expert_input: torch.Tensor      # [T*K, H] bf16 (expert-major)
    total_slots: torch.Tensor       # [1] int32
    valid_tokens: int

    def offsets(self, device=None):
        """Host-side cumulative offsets. One sync per call; used to drive cuBLAS loops."""
        return self.expert_offsets.tolist()


def a2p_moe(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_w: torch.Tensor,
    gate_w: torch.Tensor,
    topk: int,
    x_scale: float = 1.0,
    eps: float = 1e-6,
    valid_tokens: int | None = None,
):
    """Fused MoE A2P: residual + x*scale -> RMSNorm -> gate -> top-k -> dispatch.

    Returns (normed, residual_out, plan). ``plan.expert_input`` is already
    scattered to expert-major order and ready for per-expert GEMM.
    """
    tokens = x.shape[0]
    if valid_tokens is None:
        valid_tokens = tokens
    normed, residual_out = a2p_dense(x, residual, norm_w, eps=eps, x_scale=x_scale)
    topk_ids, topk_weights = _ext.moe_gate_topk(normed, gate_w, int(topk), int(valid_tokens))
    (
        expert_offsets,
        num_tokens_per_expert,
        token_slot_map,
        sorted_token_ids,
        sorted_expert_ids,
        sorted_weights,
        total_slots,
    ) = _ext.moe_dispatch(topk_ids, topk_weights, gate_w.shape[0], int(valid_tokens))
    expert_input = _ext.moe_scatter_rows(normed, token_slot_map, int(valid_tokens))
    plan = MoEPlan(
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        expert_offsets=expert_offsets,
        num_tokens_per_expert=num_tokens_per_expert,
        token_slot_map=token_slot_map,
        sorted_token_ids=sorted_token_ids,
        sorted_expert_ids=sorted_expert_ids,
        sorted_weights=sorted_weights,
        expert_input=expert_input,
        total_slots=total_slots,
        valid_tokens=valid_tokens,
    )
    return normed, residual_out, plan


def p2a_moe(
    expert_out: torch.Tensor,
    plan: MoEPlan,
    residual: torch.Tensor,
    next_norm_w: torch.Tensor,
    x_scale: float = 1.0,
    eps: float = 1e-6,
    shared_out: torch.Tensor | None = None,
):
    """Fused MoE P2A: weighted combine + optional shared + residual + next RMSNorm."""
    return tuple(
        _ext.p2a_combine(
            expert_out,
            plan.token_slot_map,
            plan.topk_weights,
            residual,
            next_norm_w,
            int(plan.valid_tokens),
            float(eps),
            float(x_scale),
            shared_out,
        )
    )


def pad_experts(expert_input: torch.Tensor, expert_offsets: torch.Tensor, num_experts: int, cap: int):
    """Expert-major [T*K,H] -> padded [E,cap,H] (zero padding). No host sync."""
    return _ext.moe_pad_experts(expert_input, expert_offsets, int(num_experts), int(cap))


def unpad_experts(padded: torch.Tensor, expert_offsets: torch.Tensor, num_experts: int, cap: int, num_rows: int):
    """Padded [E,cap,H] -> expert-major [T*K,H]. No host sync."""
    return _ext.moe_unpad_experts(padded, expert_offsets, int(num_experts), int(cap), int(num_rows))

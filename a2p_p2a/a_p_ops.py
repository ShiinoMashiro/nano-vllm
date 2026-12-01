import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from .dense_ops import _ensure_ninja

ROOT = Path(__file__).resolve().parent
BUILD_DIR = ROOT / "build"
BUILD_DIR.mkdir(parents=True, exist_ok=True)


def _build():
    _ensure_ninja()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")
    return load(
        name="a2p_p2a_a_p_cuda",
        sources=[str(ROOT / "csrc" / "a_p_fusion.cu")],
        build_directory=str(BUILD_DIR),
        extra_cuda_cflags=["-O3"],
        verbose=os.environ.get("A2P_P2A_VERBOSE", "0") == "1",
    )


_ext = _build()


def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
):
    """Per-head RMSNorm(q/k) followed by RoPE, in place on contiguous q/k views.

    Args:
        q: [T, num_q_heads, head_dim] bf16, contiguous view of QKV output.
        k: [T, num_kv_heads, head_dim] bf16, contiguous view of QKV output.
        q_weight/k_weight: [head_dim] bf16 RMSNorm weights.
        cos_sin_cache: [max_pos, 1, head_dim] fp32, first half cos, second sin.
        positions: [T] int64.
        eps: RMSNorm epsilon.
    """
    _ext.qk_norm_rope(q, k, q_weight, k_weight, cos_sin_cache, positions, float(eps))
    return q, k


def qk_norm_rope_kv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
):
    """q/k RMSNorm + RoPE + paged bf16 KV write, all in one launch.

    q/k are rewritten in place; k_cache/v_cache are flushed at slot_mapping.
    slot == -1 is skipped (same semantics as the Triton store_kvcache).
    """
    _ext.qk_norm_rope_kv(
        q, k, v, q_weight, k_weight, cos_sin_cache, positions,
        float(eps), k_cache, v_cache, slot_mapping,
    )
    return q, k


def rope_kv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
):
    """RoPE + paged bf16 KV write, without q/k RMSNorm (Granite/Llama path)."""
    _ext.rope_kv(q, k, v, cos_sin_cache, positions, k_cache, v_cache, slot_mapping)
    return q, k


def silu_mul(gate_up: torch.Tensor) -> torch.Tensor:
    """silu(gate) * up for gate_up [T, 2I], returns [T, I] bf16."""
    return _ext.silu_mul(gate_up)

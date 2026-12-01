import os

import torch
import torch.nn.functional as F
from torch import nn
import torch.distributed as dist
from transformers import GraniteMoeConfig

from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import QKVParallelLinear, ReplicatedLinear, RowParallelLinear
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead
from nanovllm.utils.context import get_context

_USE_MOE_A2P = os.getenv("NANOVLLM_MOE_A2P", "0") == "1"
_USE_EXPERT_LOOP = os.getenv("NANOVLLM_EXPERT_LOOP", "0") == "1"
_USE_A_FUSED = os.getenv("NANOVLLM_A_FUSED", "0") == "1"
_USE_A_KV_FUSED = os.getenv("NANOVLLM_A_KV_FUSED", "1") == "1"
_USE_P_FUSED = os.getenv("NANOVLLM_P_FUSED", "0") == "1"
if _USE_MOE_A2P:
    from a2p_p2a.moe_ops import a2p_moe, p2a_moe, pad_experts, unpad_experts
if _USE_A_FUSED or _USE_P_FUSED:
    from a2p_p2a.a_p_ops import rope_kv, silu_mul


class GraniteMoeAttention(nn.Module):

    def __init__(
        self,
        config: GraniteMoeConfig,
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = self.hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        # Granite uses config.attention_multiplier (1/head_dim), not 1/sqrt(head_dim).
        self.scaling = config.attention_multiplier
        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=config.attention_bias,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=config.attention_bias,
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=config.max_position_embeddings,
            base=config.rope_theta,
            rope_scaling=config.rope_scaling,
        )
        from nanovllm.layers.attention import Attention

        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        kv_fused = False
        if (_USE_A_FUSED and q.dtype == torch.bfloat16
                and self.head_dim in (64, 128)):
            context = get_context()
            k_cache = self.attn.k_cache
            v_cache = self.attn.v_cache
            can_fuse_kv = (
                _USE_A_KV_FUSED
                and context.slot_mapping is not None
                and context.slot_mapping.numel() == q.size(0)
                and k_cache.numel() and v_cache.numel()
                and k_cache.dtype == torch.bfloat16
                and v_cache.dtype == torch.bfloat16
            )
            if can_fuse_kv:
                rope_kv(q, k, v, self.rotary_emb.cos_sin_cache, positions,
                        k_cache, v_cache, context.slot_mapping)
                kv_fused = True
            else:
                q, k = self.rotary_emb(positions, q, k)
        else:
            q, k = self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v, store_kv=not kv_fused)
        return self.o_proj(o.flatten(1, -1))


class GraniteMoeExperts(nn.Module):
    """Weights are stored as [num_experts, output_size, input_size] (HF layout)."""

    def __init__(self, num_experts: int, input_size: int, output_size: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.input_size = input_size
        self.output_size = output_size
        self.weight = nn.Parameter(torch.empty(num_experts, output_size, input_size))


class GraniteMoeRouter(nn.Module):

    def __init__(self, hidden_size: int, num_experts: int) -> None:
        super().__init__()
        self.layer = ReplicatedLinear(hidden_size, num_experts, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.layer(hidden_states).float()


class GraniteMoe(nn.Module):

    def __init__(self, config: GraniteMoeConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.num_experts = config.num_local_experts
        self.top_k = config.num_experts_per_tok
        self.router = GraniteMoeRouter(self.hidden_size, self.num_experts)
        self.input_linear = GraniteMoeExperts(
            self.num_experts, self.hidden_size, 2 * self.intermediate_size
        )
        self.output_linear = GraniteMoeExperts(
            self.num_experts, self.intermediate_size, self.hidden_size
        )
        self.act_fn = nn.SiLU()

    def _activate(self, h: torch.Tensor) -> torch.Tensor:
        if _USE_P_FUSED and h.dtype == torch.bfloat16 and h.size(-1) % 16 == 0:
            rows = silu_mul(h.reshape(-1, h.size(-1)))
            return rows.view(*h.shape[:-1], self.intermediate_size)
        return self.act_fn(h[..., : self.intermediate_size]) * h[..., self.intermediate_size :]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Baseline PyTorch MoE: router -> top-k -> sort -> per-expert GEMM -> index_add.
        logits = self.router(hidden_states)
        top_k_logits, top_k_indices = logits.topk(self.top_k, dim=1)
        top_k_gates = torch.softmax(top_k_logits, dim=1).to(hidden_states.dtype)

        flat_ids = top_k_indices.flatten()
        sorted_ids, sort_idx = flat_ids.sort()
        token_idx = torch.div(sort_idx, self.top_k, rounding_mode="trunc")
        sorted_gates = top_k_gates.flatten()[sort_idx]
        expert_sizes = torch.bincount(sorted_ids, minlength=self.num_experts).tolist()

        out = torch.zeros_like(hidden_states)
        offset = 0
        for e, n in enumerate(expert_sizes):
            if n == 0:
                continue
            rows = token_idx[offset : offset + n]
            x = hidden_states[rows]
            h = torch.nn.functional.linear(x, self.input_linear.weight[e])
            h = self._activate(h)
            y = torch.nn.functional.linear(h, self.output_linear.weight[e])
            y = y * sorted_gates[offset : offset + n, None]
            out.index_add_(0, rows, y)
            offset += n
        return out

    def experts_forward_plan(self, plan) -> torch.Tensor:
        """Expert GEMM on expert-major input produced by the fused A2P dispatch."""
        offsets = plan.offsets()
        expert_input = plan.expert_input
        out = torch.empty_like(expert_input)
        for e in range(self.num_experts):
            start, end = offsets[e], offsets[e + 1]
            if end <= start:
                continue
            h = F.linear(expert_input[start:end], self.input_linear.weight[e])
            h = self._activate(h)
            out[start:end] = F.linear(h, self.output_linear.weight[e])
        return out

    def experts_forward_padded(self, plan, cap: int | None = None) -> torch.Tensor:
        """Padded batched expert GEMM, no host sync for small decode batches.

        The expert-major rows are copied into [E, cap, H], one bmm runs all
        experts, then rows are copied back to slot-major. For T<=8 (decode
        graph buckets) cap=T*topk is a fixed upper bound, so this path can be
        captured by CUDA Graph; for larger T we use the actual max count.
        """
        rows, hidden = plan.expert_input.shape
        T = rows // self.top_k
        if cap is None:
            if T <= 8:
                cap = T * self.top_k
            else:
                counts = plan.expert_offsets[1:] - plan.expert_offsets[:-1]
                cap = max(int(counts.max().item()), 1) if counts.numel() else 1
        padded = pad_experts(plan.expert_input, plan.expert_offsets, self.num_experts, cap)
        h = torch.bmm(padded, self.input_linear.weight.transpose(1, 2))
        h = self._activate(h)
        out_pad = torch.bmm(h, self.output_linear.weight.transpose(1, 2))
        return unpad_experts(out_pad, plan.expert_offsets, self.num_experts, cap, rows)


class GraniteMoeDecoderLayer(nn.Module):

    def __init__(self, config: GraniteMoeConfig) -> None:
        super().__init__()
        self.self_attn = GraniteMoeAttention(config)
        self.block_sparse_moe = GraniteMoe(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.residual_multiplier = config.residual_multiplier

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states = residual + hidden_states * self.residual_multiplier

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.block_sparse_moe(hidden_states)
        hidden_states = residual + hidden_states * self.residual_multiplier
        return hidden_states


class GraniteMoeModel(nn.Module):

    def __init__(self, config: GraniteMoeConfig) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [GraniteMoeDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.embedding_multiplier = config.embedding_multiplier
        self.rms_norm_eps = config.rms_norm_eps

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids) * self.embedding_multiplier
        if _USE_MOE_A2P:
            return self.forward_fused(positions, hidden_states)
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states)
        return self.norm(hidden_states)

    def forward_fused(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        """Fused A2P/P2A path.

        The layer structure is identical to GraniteMoeDecoderLayer, but the
        post-attention boundary (add + post-norm + gate + dispatch) and the
        post-MoE boundary (combine + add + next input norm) are single ops.
        The next layer's input_layernorm is folded into the previous P2A.
        """
        residual = hidden_states
        attn_input = self.layers[0].input_layernorm(hidden_states)
        num_layers = len(self.layers)
        for i, layer in enumerate(self.layers):
            attn_out = layer.self_attn(positions, attn_input)
            moe = layer.block_sparse_moe
            normed, residual, plan = a2p_moe(
                attn_out,
                residual,
                layer.post_attention_layernorm.weight,
                moe.router.layer.weight,
                topk=moe.top_k,
                x_scale=layer.residual_multiplier,
                eps=self.rms_norm_eps,
            )
            expert_out = (
                moe.experts_forward_plan(plan)
                if _USE_EXPERT_LOOP
                else moe.experts_forward_padded(plan)
            )
            next_norm_w = (
                self.layers[i + 1].input_layernorm.weight
                if i + 1 < num_layers
                else self.norm.weight
            )
            attn_input, residual = p2a_moe(
                expert_out,
                plan,
                residual,
                next_norm_w,
                x_scale=layer.residual_multiplier,
                eps=self.rms_norm_eps,
            )
        return attn_input


class GraniteMoeForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
    }

    def __init__(self, config: GraniteMoeConfig) -> None:
        super().__init__()
        self.model = GraniteMoeModel(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight.data = self.model.embed_tokens.weight.data
        self.logits_scaling = config.logits_scaling

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states) / self.logits_scaling

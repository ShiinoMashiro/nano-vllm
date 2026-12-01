import pytest
import torch

from a2p_p2a.a_p_ops import qk_norm_rope, qk_norm_rope_kv, rope_kv, silu_mul
from a2p_p2a.moe_ops import a2p_moe, p2a_moe, pad_experts, unpad_experts
from a2p_p2a.reference import ref_a2p_moe, ref_p2a_moe, ref_qk_norm_rope, ref_silu_mul
from nanovllm.layers.rotary_embedding import get_rope

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

H, E, K = 1024, 32, 8
X_SCALE, EPS = 0.22, 1e-6


def _inputs(T, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, generator=g)
    residual = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, generator=g)
    norm_w = torch.randn(H, device="cuda", dtype=torch.bfloat16, generator=g)
    gate_w = torch.randn(E, H, device="cuda", dtype=torch.bfloat16, generator=g)
    expert_out = torch.randn(T * K, H, device="cuda", dtype=torch.bfloat16, generator=g)
    return x, residual, norm_w, gate_w, expert_out


@pytest.mark.parametrize("T", [1, 7, 16, 64])
@pytest.mark.parametrize("x_scale", [1.0, 0.22])
def test_a2p_matches_reference(T, x_scale):
    x, residual, norm_w, gate_w, _ = _inputs(T)
    normed, res, plan = a2p_moe(x, residual, norm_w, gate_w, K, x_scale=x_scale, eps=EPS)
    ref_normed, ref_res, ref_plan = ref_a2p_moe(
        x, residual, norm_w, gate_w, K, x_scale=x_scale, eps=EPS
    )
    assert torch.equal(plan.topk_ids, ref_plan.topk_ids)
    torch.testing.assert_close(plan.topk_weights, ref_plan.topk_weights, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(normed.float(), ref_normed.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(res.float(), ref_res.float(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("T", [1, 7, 16, 64])
@pytest.mark.parametrize("with_shared", [False, True])
def test_p2a_matches_reference(T, with_shared):
    x, residual, norm_w, gate_w, expert_out = _inputs(T, seed=1)
    _, res, plan = a2p_moe(x, residual, norm_w, gate_w, K, x_scale=X_SCALE, eps=EPS)
    shared = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) if with_shared else None
    normed, residual_out = p2a_moe(
        expert_out, plan, res, norm_w, x_scale=X_SCALE, eps=EPS, shared_out=shared
    )
    ref_normed, ref_res = ref_p2a_moe(
        expert_out, plan, res, norm_w, x_scale=X_SCALE, eps=EPS, shared_out=shared
    )
    torch.testing.assert_close(normed.float(), ref_normed.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(residual_out.float(), ref_res.float(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("T", [1, 4, 16])
def test_pad_unpad_experts_roundtrip(T):
    x, residual, norm_w, gate_w, _ = _inputs(T, seed=2)
    _, _, plan = a2p_moe(x, residual, norm_w, gate_w, K, x_scale=X_SCALE, eps=EPS)
    cap = T * K
    padded = pad_experts(plan.expert_input, plan.expert_offsets, E, cap)
    out = unpad_experts(padded, plan.expert_offsets, E, cap, T * K)
    total = int(plan.expert_offsets[-1].item())
    torch.testing.assert_close(out[:total], plan.expert_input[:total])


def test_invalid_tokens_are_masked():
    T = 16
    valid = T - 3
    x, residual, norm_w, gate_w, expert_out = _inputs(T, seed=3)
    normed, res, plan = a2p_moe(
        x, residual, norm_w, gate_w, K, x_scale=X_SCALE, eps=EPS, valid_tokens=valid
    )
    assert (plan.topk_ids[valid:] == -1).all()
    assert (plan.token_slot_map[valid:] == -1).all()
    p2a_normed, p2a_res = p2a_moe(
        expert_out, plan, res, norm_w, x_scale=X_SCALE, eps=EPS
    )
    assert torch.count_nonzero(p2a_normed[valid:]) == 0
    assert torch.count_nonzero(p2a_res[valid:]) == 0


def _make_qkv(T, Hq, Hk, D, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    qkv = torch.randn(T, (Hq + 2 * Hk) * D, device="cuda", dtype=torch.bfloat16, generator=g)
    q = qkv[:, : Hq * D].view(T, Hq, D)
    k = qkv[:, Hq * D : (Hq + Hk) * D].view(T, Hk, D)
    return q, k


@pytest.mark.parametrize("T", [1, 7, 64, 129])
@pytest.mark.parametrize("Hq,Hk,D", [(16, 8, 128), (32, 8, 64)])
@pytest.mark.parametrize("warps", ["1", "4", "8"])
def test_qk_norm_rope_matches_reference(T, Hq, Hk, D, warps, monkeypatch):
    monkeypatch.setenv("A2P_A_WARPS", warps)
    q, k = _make_qkv(T, Hq, Hk, D, seed=4)
    g = torch.Generator(device="cuda").manual_seed(5)
    qw = torch.randn(D, device="cuda", dtype=torch.bfloat16, generator=g)
    kw = torch.randn(D, device="cuda", dtype=torch.bfloat16, generator=g)
    rope = get_rope(D, rotary_dim=D, max_position=4096, base=1e6).to("cuda")
    pos = torch.arange(T, device="cuda", dtype=torch.int64)
    ref_q, ref_k = ref_qk_norm_rope(q.clone(), k.clone(), qw, kw, rope.cos_sin_cache, pos, EPS)
    qk_norm_rope(q, k, qw, kw, rope.cos_sin_cache, pos, EPS)
    torch.testing.assert_close(q.float(), ref_q.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k.float(), ref_k.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("T", [1, 4, 37, 500])
@pytest.mark.parametrize("I", [256, 6144])
def test_silu_mul_matches_reference(T, I):
    g = torch.Generator(device="cuda").manual_seed(6)
    gate_up = torch.randn(T, 2 * I, device="cuda", dtype=torch.bfloat16, generator=g)
    out = silu_mul(gate_up)
    ref = ref_silu_mul(gate_up)
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("T", [1, 7, 64])
@pytest.mark.parametrize("Hq,Hk,D", [(16, 8, 128), (32, 8, 64)])
def test_qk_norm_rope_kv_matches_cache_reference(T, Hq, Hk, D):
    q, k = _make_qkv(T, Hq, Hk, D, seed=7)
    # v is the third QKV slice; keep the real token stride.
    qkv = torch.randn(T, (Hq + 2 * Hk) * D, device="cuda", dtype=torch.bfloat16)
    q = qkv[:, : Hq * D].view(T, Hq, D)
    k = qkv[:, Hq * D : (Hq + Hk) * D].view(T, Hk, D)
    v = qkv[:, (Hq + Hk) * D :].view(T, Hk, D)
    g = torch.Generator(device="cuda").manual_seed(8)
    qw = torch.randn(D, device="cuda", dtype=torch.bfloat16, generator=g)
    kw = torch.randn(D, device="cuda", dtype=torch.bfloat16, generator=g)
    rope = get_rope(D, rotary_dim=D, max_position=4096, base=1e6).to("cuda")
    pos = torch.arange(T, device="cuda", dtype=torch.int64)

    num_slots = T + 5
    k_cache = torch.randn(num_slots, Hk * D, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.randn(num_slots, Hk * D, device="cuda", dtype=torch.bfloat16)
    k0, v0 = k_cache.clone(), v_cache.clone()
    perm = torch.randperm(num_slots, device="cuda")[:T].to(torch.int32)
    perm[::4] = -1
    ref_q, ref_k = ref_qk_norm_rope(q.clone(), k.clone(), qw, kw, rope.cos_sin_cache, pos, EPS)

    qk_norm_rope_kv(q, k, v, qw, kw, rope.cos_sin_cache, pos, EPS,
                    k_cache, v_cache, perm)
    torch.testing.assert_close(q.float(), ref_q.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k.float(), ref_k.float(), rtol=2e-2, atol=2e-2)

    written = {int(s) for s in perm.tolist() if s >= 0}
    for slot in range(num_slots):
        if slot not in written:
            assert torch.equal(k_cache[slot], k0[slot])
            assert torch.equal(v_cache[slot], v0[slot])
    for t in range(T):
        slot = int(perm[t].item())
        if slot < 0:
            continue
        torch.testing.assert_close(
            k_cache[slot].view(Hk, D).float(), ref_k[t].float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(
            v_cache[slot].view(Hk, D).float(), v[t].float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("T", [1, 4, 37, 500])
def test_qk_norm_rope_kv_ignores_unwritten_cache(T):
    Hq, Hk, D = 16, 8, 128
    q, k = _make_qkv(T, Hq, Hk, D, seed=9)
    v = torch.randn(T, Hk, D, device="cuda", dtype=torch.bfloat16)
    qw = torch.ones(D, device="cuda", dtype=torch.bfloat16)
    kw = torch.ones(D, device="cuda", dtype=torch.bfloat16)
    rope = get_rope(D, rotary_dim=D, max_position=4096, base=1e6).to("cuda")
    pos = torch.arange(T, device="cuda", dtype=torch.int64)
    k_cache = torch.zeros(T + 3, Hk * D, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.zeros(T + 3, Hk * D, device="cuda", dtype=torch.bfloat16)
    slots = torch.full((T,), -1, device="cuda", dtype=torch.int32)
    qk_norm_rope_kv(q, k, v, qw, kw, rope.cos_sin_cache, pos, EPS,
                    k_cache, v_cache, slots)
    assert torch.count_nonzero(k_cache) == 0
    assert torch.count_nonzero(v_cache) == 0


@pytest.mark.parametrize("T", [1, 7, 64])
@pytest.mark.parametrize("Hq,Hk,D", [(16, 8, 64), (16, 8, 128)])
def test_rope_kv_matches_reference(T, Hq, Hk, D):
    q, k = _make_qkv(T, Hq, Hk, D, seed=10)
    v = torch.randn(T, Hk, D, device="cuda", dtype=torch.bfloat16)
    rope = get_rope(D, rotary_dim=D, max_position=4096, base=10000).to("cuda")
    pos = torch.arange(T, device="cuda", dtype=torch.int64)
    cos_sin = rope.cos_sin_cache[pos]
    cos, sin = cos_sin.chunk(2, dim=-1)
    from nanovllm.layers.rotary_embedding import apply_rotary_emb
    ref_q = apply_rotary_emb(q.clone(), cos, sin)
    ref_k = apply_rotary_emb(k.clone(), cos, sin)
    slots = torch.arange(T, device="cuda", dtype=torch.int32) + 2
    k_cache = torch.zeros(T + 4, Hk * D, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.zeros(T + 4, Hk * D, device="cuda", dtype=torch.bfloat16)
    rope_kv(q, k, v, rope.cos_sin_cache, pos, k_cache, v_cache, slots)
    torch.testing.assert_close(q.float(), ref_q.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k.float(), ref_k.float(), rtol=2e-2, atol=2e-2)
    for t in range(T):
        slot = int(slots[t].item())
        torch.testing.assert_close(k_cache[slot].view(Hk, D).float(), ref_k[t].float(),
                                   rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(v_cache[slot].view(Hk, D).float(), v[t].float())


def test_rope_kv_llama3_scaling():
    Hq, Hk, D, T = 32, 8, 64, 7
    q, k = _make_qkv(T, Hq, Hk, D, seed=11)
    v = torch.randn(T, Hk, D, device="cuda", dtype=torch.bfloat16)
    rope = get_rope(
        D, rotary_dim=D, max_position=4096, base=500000,
        rope_scaling={
            "rope_type": "llama3", "factor": 32.0,
            "low_freq_factor": 1.0, "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        },
    ).to("cuda")
    pos = torch.arange(T, device="cuda", dtype=torch.int64)
    cos_sin = rope.cos_sin_cache[pos]
    cos, sin = cos_sin.chunk(2, dim=-1)
    from nanovllm.layers.rotary_embedding import apply_rotary_emb
    ref_q = apply_rotary_emb(q.clone(), cos, sin)
    ref_k = apply_rotary_emb(k.clone(), cos, sin)
    slots = torch.arange(T, device="cuda", dtype=torch.int32)
    k_cache = torch.zeros(T, Hk * D, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.zeros(T, Hk * D, device="cuda", dtype=torch.bfloat16)
    rope_kv(q, k, v, rope.cos_sin_cache, pos, k_cache, v_cache, slots)
    torch.testing.assert_close(q.float(), ref_q.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k.float(), ref_k.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k_cache.view(T, Hk, D).float(), ref_k.float(),
                               rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(v_cache.view(T, Hk, D).float(), v.float())

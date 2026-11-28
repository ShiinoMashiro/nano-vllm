import pytest
import torch

from a2p_p2a.moe_ops import a2p_moe, p2a_moe, pad_experts, unpad_experts
from a2p_p2a.reference import ref_a2p_moe, ref_p2a_moe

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

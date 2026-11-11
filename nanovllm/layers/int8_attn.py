"""int8 KV decode attention:融合 gather + 反量化 + online softmax 的 Triton kernel(v2)。

动机:materialize 路径每层要 gather→cast→乘 scale 物化成 bf16,再调 flash-attn,
多一遍 KV 读写,实测 TPOT 回退。本 kernel 直接在寄存器里读 int8、乘 scale、算 attention,
省掉物化;按 **kv head 分组**(GROUP 个 q head 共享一次 K/V 读取),避免 GQA 重复读。

语义:单 query token/seq 的 decode(causal 自动满足——query 在序列末尾,可见全部上下文)。
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _int8_paged_decode_kernel(
    q_ptr,          # [B, Hq, D] bf16
    k_ptr,          # [num_slots, Hkv*D] int8
    v_ptr,          # [num_slots, Hkv*D] int8
    ks_ptr,         # [num_slots, Hkv] fp16
    vs_ptr,         # [num_slots, Hkv] fp16
    bt_ptr,         # [B, MAX_BLOCKS] int32
    sl_ptr,         # [B] int32
    o_ptr,          # [B, Hq, D] bf16
    stride_qb, stride_qh, stride_ob, stride_oh, stride_bt,
    sm_scale,
    Hq: tl.constexpr, Hkv: tl.constexpr, GROUP: tl.constexpr,
    D: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_SIZE: tl.constexpr, MAX_BLOCKS: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // Hkv
    kvh = pid % Hkv
    h0 = kvh * GROUP
    seq_len = tl.load(sl_ptr + b)

    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BLOCK_N)
    offs_g = tl.arange(0, GROUP)

    # q: [GROUP, D],预先乘 softmax scale
    q = tl.load(q_ptr + b * stride_qb + (h0 + offs_g)[:, None] * stride_qh + offs_d[None, :])
    q = q.to(tl.float32) * sm_scale

    m_i = tl.full([GROUP], -1e30, tl.float32)
    l_i = tl.zeros([GROUP], tl.float32)
    acc = tl.zeros([GROUP, D], tl.float32)
    kv_stride = Hkv * D

    n_iter = tl.cdiv(seq_len, BLOCK_N)
    for it in range(0, n_iter):
        pos = it * BLOCK_N + offs_n
        mask = pos < seq_len
        blk = tl.minimum(pos // BLOCK_SIZE, MAX_BLOCKS - 1)
        bt = tl.load(bt_ptr + b * stride_bt + blk, mask=mask, other=0)
        slot = bt * BLOCK_SIZE + (pos % BLOCK_SIZE)
        slot = tl.where(mask, slot, 0)
        row = slot[:, None] * kv_stride + kvh * D + offs_d[None, :]

        k = tl.load(k_ptr + row, mask=mask[:, None], other=0).to(tl.float32)
        ks = tl.load(ks_ptr + slot * Hkv + kvh, mask=mask, other=1.0).to(tl.float32)
        k = k * ks[:, None]

        qk = tl.sum(k[None, :, :] * q[:, None, :], axis=2)     # [GROUP, BLOCK_N]
        qk = tl.where(mask[None, :], qk, -1e30)
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_new[:, None]) * mask[None, :].to(tl.float32)
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v = tl.load(v_ptr + row, mask=mask[:, None], other=0).to(tl.float32)
        vs = tl.load(vs_ptr + slot * Hkv + kvh, mask=mask, other=1.0).to(tl.float32)
        v = v * vs[:, None]
        acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v[None, :, :], axis=1)
        m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(o_ptr + b * stride_ob + (h0 + offs_g)[:, None] * stride_oh + offs_d[None, :],
             acc.to(tl.bfloat16))


def int8_paged_attention_decode(q, k_cache, v_cache, k_scale, v_scale,
                                block_tables, seq_lens, scale, block_size):
    """q: [B, Hq, D];k_cache/v_cache: [num_blocks, block_size, Hkv, D] int8;
    k_scale/v_scale: [num_blocks*block_size, Hkv];block_tables: [B, MAX_BLOCKS] int32。"""
    B, Hq, D = q.shape
    Hkv = k_cache.size(2)
    assert Hq % Hkv == 0, "GQA: Hq 必须是 Hkv 的整数倍"
    k_flat = k_cache.view(-1, Hkv * D)
    v_flat = v_cache.view(-1, Hkv * D)
    o = torch.empty_like(q)
    grid = (B * Hkv,)
    _int8_paged_decode_kernel[grid](
        q, k_flat, v_flat, k_scale, v_scale, block_tables, seq_lens, o,
        q.stride(0), q.stride(1), o.stride(0), o.stride(1), block_tables.stride(0),
        scale,
        Hq=Hq, Hkv=Hkv, GROUP=Hq // Hkv,
        D=D, BLOCK_N=64, BLOCK_SIZE=block_size, MAX_BLOCKS=block_tables.size(1),
        num_warps=8,
    )
    return o

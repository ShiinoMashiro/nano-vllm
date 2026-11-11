"""attention 路径微基准:bf16 paged / int8-materialize / int8-fused 单次调用耗时与等效带宽。
用法:python tools/microbench_attn.py  (固定参数集,无需模型)
"""
import math, torch, triton
from flash_attn import flash_attn_with_kvcache, flash_attn_varlen_func
from nanovllm.layers.int8_attn import int8_paged_attention_decode

dev = "cuda"; Hq, Hkv, D = 16, 8, 128; BS = 256; scale = 1.0 / math.sqrt(D)
torch.manual_seed(0)

def make(B, L):
    nblk = (L + BS - 1) // BS
    NB = B * nblk
    bt = torch.arange(NB, dtype=torch.int32, device=dev).view(B, nblk)
    lens = torch.full((B,), L, dtype=torch.int32, device=dev)
    q = torch.randn(B, Hq, D, device=dev, dtype=torch.bfloat16)
    k8 = torch.randint(-127, 127, (NB, BS, Hkv, D), dtype=torch.int8, device=dev)
    v8 = torch.randint(-127, 127, (NB, BS, Hkv, D), dtype=torch.int8, device=dev)
    ks = (torch.rand(NB * BS, Hkv, device=dev) * 0.01 + 0.001).half()
    vs = (torch.rand(NB * BS, Hkv, device=dev) * 0.01 + 0.001).half()
    kb = k8.view(NB, BS, Hkv, D).to(torch.bfloat16) * 0.005
    vb = v8.view(NB, BS, Hkv, D).to(torch.bfloat16) * 0.005
    return B, L, bt, lens, q, k8, v8, ks, vs, kb, vb

def timeit(fn, n=50):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(n): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / n

def bench(B, L):
    B, L, bt, lens, q, k8, v8, ks, vs, kb, vb = make(B, L)
    # ① bf16 paged decode
    f_bf = lambda: flash_attn_with_kvcache(q.unsqueeze(1), kb, vb, cache_seqlens=lens, block_table=bt, softmax_scale=scale, causal=True)
    # ② int8 materialize(v1):gather+反量化 再走 varlen
    cu_k = torch.cumsum(lens, 0, dtype=torch.int32); cu_k = torch.cat([torch.zeros(1, dtype=torch.int32, device=dev), cu_k])
    nblk = (L + BS - 1) // BS
    idx = torch.cat([(bt[i, :nblk][:, None] * BS + torch.arange(BS, device=dev)[None, :]).flatten() for i in range(B)]).int()
    idx = idx.view(B, nblk * BS).flatten()[: B * L]   # 去掉每 seq 末块 padding
    def f_mat():
        kb16 = ks.to(torch.bfloat16); vb16 = vs.to(torch.bfloat16)
        k_rows = k8.view(-1, Hkv * D)[idx].view(-1, Hkv, D).to(torch.bfloat16) * kb16[idx].unsqueeze(-1)
        v_rows = v8.view(-1, Hkv * D)[idx].view(-1, Hkv, D).to(torch.bfloat16) * vb16[idx].unsqueeze(-1)
        return flash_attn_varlen_func(q, k_rows, v_rows, max_seqlen_q=1, cu_seqlens_q=torch.arange(B + 1, dtype=torch.int32, device=dev),
                                      max_seqlen_k=L, cu_seqlens_k=cu_k, softmax_scale=scale, causal=True)
    # ③ int8 fused(v2)
    f_tri = lambda: int8_paged_attention_decode(q, k8, v8, ks, vs, bt, lens, scale, BS)

    kv_bf = B * L * 2 * Hkv * D * 2 / 1e9      # GB
    kv_i8 = kv_bf / 2
    t_bf, t_mat, t_tri = timeit(f_bf), timeit(f_mat), timeit(f_tri)
    print(f"B={B:2d} L={L:5d} | bf16 {t_bf:8.3f}ms ({kv_bf/t_bf*1e3:6.0f} GB/s) | "
          f"mat {t_mat:8.3f}ms ({kv_i8/t_mat*1e3:6.0f} GB/s) | tri {t_tri:8.3f}ms ({kv_i8/t_tri*1e3:6.0f} GB/s) | "
          f"tri/mat={t_tri/t_mat:.2f} tri/bf16={t_tri/t_bf:.2f}")

print("| shape | bf16 paged | int8 materialize | int8 fused | fused/mat | fused/bf16 |")
print("| --- | --- | --- | --- | --- | --- |")
for B, L in [(1, 512), (1, 2048), (4, 2048), (8, 2048), (4, 4096), (16, 2048)]:
    bench(B, L)

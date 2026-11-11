"""int8 融合 kernel 数值正确性单测:与 torch 反量化 + 手工 attention 参考实现对比。"""
import torch, math
from nanovllm.layers.int8_attn import int8_paged_attention_decode

torch.manual_seed(0)
B, Hq, Hkv, D = 2, 16, 8, 128
BLOCK_SIZE, NB = 256, 8
MAXB = 4
dev = "cuda"
GROUP = Hq // Hkv

# 造 int8 cache + per-token-per-head scale
k_cache = torch.randint(-127, 128, (NB, BLOCK_SIZE, Hkv, D), dtype=torch.int8, device=dev)
v_cache = torch.randint(-127, 128, (NB, BLOCK_SIZE, Hkv, D), dtype=torch.int8, device=dev)
slots = NB * BLOCK_SIZE
k_scale = (torch.rand(slots, Hkv, device=dev, dtype=torch.float32) * 0.01 + 0.001).to(torch.float16)
v_scale = (torch.rand(slots, Hkv, device=dev, dtype=torch.float32) * 0.01 + 0.001).to(torch.float16)

seq_lens = torch.tensor([300, 137], dtype=torch.int32, device=dev)
bt = torch.full((B, MAXB), -1, dtype=torch.int32, device=dev)
bt[0, :2] = torch.tensor([0, 1]); bt[1, :1] = torch.tensor([2])

q = torch.randn(B, Hq, D, device=dev, dtype=torch.bfloat16)
scale = 1.0 / math.sqrt(D)

out = int8_paged_attention_decode(q, k_cache, v_cache, k_scale, v_scale, bt, seq_lens, scale, BLOCK_SIZE)

# 参考实现:按 slot 反量化整段 KV,再逐 seq 做 attention
kf = k_cache.view(-1, Hkv * D); vf = v_cache.view(-1, Hkv * D)
ref = torch.empty_like(out)
for b in range(B):
    L = int(seq_lens[b].item())
    blocks = int((L + BLOCK_SIZE - 1) // BLOCK_SIZE)
    idx = torch.cat([bt[b, i] * BLOCK_SIZE + torch.arange(BLOCK_SIZE, device=dev) for i in range(blocks)])[:L]
    K = kf[idx].view(L, Hkv, D).float() * k_scale[idx].unsqueeze(-1)      # [L,Hkv,D]
    V = vf[idx].view(L, Hkv, D).float() * v_scale[idx].unsqueeze(-1)
    for h in range(Hq):
        kvh = h // GROUP
        qh = q[b, h].float() * scale
        scores = (qh[None, :] * K[:, kvh, :]).sum(-1)                     # [L]
        p = torch.softmax(scores, dim=-1)
        ref[b, h] = (p[:, None] * V[:, kvh, :]).sum(0).to(torch.bfloat16)

diff = (out.float() - ref.float()).abs()
cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
print(f"max|Δ|={diff.max().item():.3e}  mean|Δ|={diff.mean().item():.3e}  cosine={cos.item():.8f}")
print("判定:", "PASS" if cos.item() > 0.999 else "FAIL")

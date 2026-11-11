"""int8 KV 三后端 TPOT 矩阵:bf16 / int8-materialize / int8-triton × (batch, seqlen)。
用法:BACKEND=bf16|mat|tri BATCH=1 SEQ=2048 python tools/bench_int8_attn.py
"""
import os, time, torch
from nanovllm import LLM, SamplingParams
B = int(os.environ.get("BATCH", 1)); L = int(os.environ.get("SEQ", 512))
backend = os.environ.get("BACKEND", "bf16")
MODEL = os.path.expanduser("~/huggingface/Qwen3-1.7B")
kw = dict(enforce_eager=True, max_model_len=8192)
if backend == "mat":
    kw.update(kv_cache_dtype="int8", kv_attn_backend="materialize")
elif backend == "tri":
    kw.update(kv_cache_dtype="int8", kv_attn_backend="triton")
llm = LLM(MODEL, **kw)
STEPS = 32
prompts = [[1000 + (i * 37 + j) % 5000 for j in range(L)] for i in range(B)]
llm.generate(prompts, SamplingParams(temperature=0, max_tokens=4, ignore_eos=True), use_tqdm=False)  # warmup
def timed(n):
    t = time.time(); llm.generate(prompts, SamplingParams(temperature=0, max_tokens=n, ignore_eos=True), use_tqdm=False); return time.time() - t
t1 = min(timed(1) for _ in range(3))           # 纯 prefill
t33 = min(timed(STEPS + 1) for _ in range(3))  # prefill + STEPS 步 decode
tpot = (t33 - t1) / STEPS
print(f"  {backend:4s} B={B:2d} L={L:5d}  TTFT={t1*1000:8.1f} ms  TPOT={tpot*1000:7.2f} ms  聚合={B/tpot:8.0f} tok/s")

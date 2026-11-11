"""三种后端一致性与性能对照:bf16 / int8-materialize / int8-triton(fused)。
用法:KV_MODE=bf16|int8 KV_BACKEND=materialize|triton python tools/kv_backend_check.py
输出:/tmp/kvout_<mode>_<backend>.json + 吞吐
"""
import json, os, sys, time
from nanovllm import LLM, SamplingParams

mode = os.environ.get("KV_MODE", "bf16")
backend = os.environ.get("KV_BACKEND", "materialize")
MODEL = os.path.expanduser("~/huggingface/Qwen3-1.7B")
PROMPTS = [
    "用一句话介绍你自己", "写一首关于秋天的五言绝句", "推荐三本适合初学者的编程书籍,并说明理由",
    "解释什么是大语言模型的KV缓存", "Explain the difference between TCP and UDP in one paragraph.",
    "What causes the seasons on Earth?", "Write a Python function that checks if a number is prime.",
    "用Python实现快速排序,附注释", "Write a SQL query to find the second highest salary from an employees table.",
    "用bash写一个统计当前目录下文件总数的命令并解释",
]
kw = dict(enforce_eager=True, max_model_len=2048, kv_cache_dtype=mode)
if mode == "int8":
    kw["kv_attn_backend"] = backend
llm = LLM(MODEL, **kw)
cfg = llm.model_runner.config
print(f"[{mode}/{backend}] blocks={cfg.num_kvcache_blocks}")

tok = llm.tokenizer
chat = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in PROMPTS]
sp = SamplingParams(temperature=0, max_tokens=128)
t = time.time()
outs = llm.generate(chat, sp, use_tqdm=False)
dt = time.time() - t
n_out = sum(len(o["token_ids"]) for o in outs)
json.dump([o["token_ids"] for o in outs], open(f"/tmp/kvout_{mode}_{backend}.json", "w"))
print(f"[{mode}/{backend}] 完成 {n_out} tok, {dt:.1f}s, {n_out/dt:.1f} tok/s -> /tmp/kvout_{mode}_{backend}.json")

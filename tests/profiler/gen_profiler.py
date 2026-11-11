import os
import torch
from torch.profiler import profile, ProfilerActivity
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer

path = os.path.expanduser("~/huggingface/Qwen3-1.7B/")

llm = LLM(path, enforce_eager=True, max_model_len=2048)
tokenizer = AutoTokenizer.from_pretrained(path)

prompts = [tokenizer.apply_chat_template(
    [{"role": "user", "content": "写一首关于秋天的短诗"}],
    tokenize=False, add_generation_prompt=True)]

sp = SamplingParams(temperature=0.6, max_tokens=256) # 目前不支持贪婪采样？  temperature 不能为0
llm.generate(prompts, sp)  # warmup,排除首步编译/初始化干扰

with profile(activities=[ProfilerActivity.CPU]) as prof:
    llm.generate(prompts, sp)

prof.export_chrome_trace("trace_eager.json")
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
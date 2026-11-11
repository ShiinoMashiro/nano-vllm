import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    kv_cache_dtype: str = "bf16"
    kv_attn_backend: str = "materialize"   # int8 KV 读路径:materialize | triton(融合反量化)

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        assert self.kv_cache_dtype in ("bf16", "int8")
        assert self.kv_attn_backend in ("materialize", "triton")
        if self.kv_cache_dtype == "int8" and self.kv_attn_backend == "materialize":
            # materialize 路径的 gather 形状依赖数据,与 CUDA graph 静态形状不兼容
            assert self.enforce_eager, "int8 + materialize 目前仅支持 enforce_eager=True"
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)

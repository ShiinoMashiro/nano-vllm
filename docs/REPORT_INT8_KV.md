# int8 KVCache 实验报告(v1 materialize → v2 融合 kernel)

> 日期 2026-11-11 | 分支 `feat/int8-kv-fused` | 环境:RTX 3060 Ti 8GB / WSL2 / torch 2.8.0 / nano-vllm / Qwen3-1.7B
> **诚实边界**:本报告全部数字来自单 die GPU(Ampere)。§6 的双 die 分析是**设计推演,未在国产 LPU 上实测**,简历表述必须区分。

---

## 1. 摘要

| 结论 | 数据 |
| --- | --- |
| v2 融合 kernel 数值正确 | 与 torch 参考实现 **bit-exact**(cosine=1.0,max\|Δ\|=0) |
| v2 相对 v1(materialize) | **kernel 时间 1.6~4.5× 更快**(microbench),端到端 TPOT **降 19~36%** |
| v2 相对 bf16(flash-attn) | 不饱和形状 ≈持平(-4%~+20%);**饱和形状 -49%**(int8 容量 ×2 避免抢占) |
| 仍未追平 flash-attn | kernel 时间仍是 flash-attn 的 **3~9×**,根因:无 split-KV、无 tensor core、无 SMEM 分级 |

---

## 2. 实现(v2)

### 2.1 设计要点

单 kernel 完成 **gather(int8) → 反量化 → QK → online softmax → PV**,消除 v1 的物化往返。

| 设计点 | 选择 | 理由 |
| --- | --- | --- |
| 并行粒度 | 每 `(seq, kv_head)` 一个 program | **按 kv head 分组**:GROUP 个 q head 共享一次 K/V 读取,避免 GQA 重复读 |
| q 布局 | `[GROUP, D]`,预乘 softmax scale | 一次载入,循环内复用 |
| 累加精度 | fp32(m/l/acc) | 长上下文数值稳定 |
| 分块 | BLOCK_N=64,沿 block_table 推进 | 与 block_size=256 解耦(一块内多次迭代) |
| 掩码 | `pos < seq_len` + sentinel `-1e30` | 末块/末 chunk 的部分有效 |
| 无 split-KV | 单 program 循环全上下文 | **已知短板**,见 §5.2 |

### 2.2 文件

- `nanovllm/layers/int8_attn.py`:kernel `_int8_paged_decode_kernel` + `int8_paged_attention_decode`
- `nanovllm/config.py`:`kv_attn_backend ∈ {materialize, triton}`
- `nanovllm/layers/attention.py`:decode 分支按后端分派;prefill 仍走 v1(materialize)
- `tools/`: `test_int8_attn.py`(数值单测)、`microbench_attn.py`(kernel 微基准)、`bench_int8_attn.py`(端到端 TPOT)、`kv_backend_check.py`(三后端一致性)

---

## 3. 正确性

### 3.1 kernel 数值单测(`tools/test_int8_attn.py`)

合成数据(Hq=16/Hkv=8/D=128,seq_len 300/137,block_size 256)与"torch 逐 seq 反量化 + 手工 softmax"参考对比:

```
max|Δ| = 0.000e+00   mean|Δ| = 0.000e+00   cosine = 1.00000000   → PASS
```

(逐元素差为 0 是因为两端都 fp32 累加、输出统一 cast bf16,bf16 舍入掩盖了 fp32 末位差异。)

### 3.2 三后端 token 级对照(`tools/kv_backend_check.py`,10 prompt greedy×128)

| 对比 | 首异位置 | 解读 |
| --- | --- | --- |
| int8-materialize vs int8-triton | [38,50,4,42,24,62,122,128,128,4] | 两条读路径数值等价但实现不同 → 近并列处翻转,属**良性分岔** |
| bf16 vs int8(两种实现) | 全部位置 2 | 量化扰动的预期分岔(与 v1 报告一致) |

结论:融合 kernel 与 v1 在数值上等价(单测 bit-exact);token 分岔由"不同实现的舍入顺序 + 贪心混沌"造成,不是精度事故。语义抽检两侧输出均连贯。

---

## 4. 性能

### 4.1 kernel 微基准(单层一次 attention,合成数据,50 次均值)

| shape(B×L) | bf16 paged (flash-attn) | v1 materialize | v2 fused | v2/v1 | v2/bf16 | v2 等效带宽 |
| --- | --- | --- | --- | --- | --- | --- |
| 1×512 | 0.033 ms | 0.424 ms | **0.094 ms** | 0.22 | 2.84 | 11 GB/s |
| 1×2048 | 0.042 ms | 0.672 ms | **0.376 ms** | 0.56 | 8.93 | 11 GB/s |
| 4×2048 | 0.111 ms | 0.616 ms | **0.379 ms** | 0.62 | 3.43 | 44 GB/s |
| 8×2048 | 0.197 ms | 1.273 ms | **0.712 ms** | 0.56 | 3.62 | 47 GB/s |
| 4×4096 | 0.175 ms | 1.008 ms | **0.647 ms** | 0.64 | 3.69 | 52 GB/s |
| 16×2048 | 0.333 ms | 2.210 ms | **1.301 ms** | 0.59 | 3.91 | 52 GB/s |

读法:
- **v2 比 v1 快 1.6~4.5×**——融合消除"gather→cast→mul→再进 flash-attn"的物化往返(v1 的等效带宽只有 2~33 GB/s,几乎全耗在中间张量上)
- **但 v2 仍是 flash-attn 的 3~9×**,free-attn 能跑到 64~403 GB/s,我们只有 11~52 GB/s
- 规律:v2 带宽随 `B×Hkv`(program 数)上升,1×2048 只有 8 个 program → 11 GB/s;16×2048 有 128 个 → 52 GB/s

### 4.2 端到端 TPOT(eager,真实模型,Qwen3-1.7B)

| shape(B×L) | bf16 | v1 materialize | v2 fused | v2 vs bf16 | v2 vs v1 |
| --- | --- | --- | --- | --- | --- |
| 1×512 | 25.6 ms | 38.9 ms | **26.9 ms** | +5% | **-31%** |
| 1×2048 | 25.7 ms | 38.3 ms | **30.9 ms** | +20% | **-19%** |
| 8×1024 | 29.4 ms | 39.0 ms | **28.3 ms** | -4% | **-28%** |
| 16×1024 | 59.5 ms | 47.2 ms | **30.2 ms** | **-49%** | **-36%** |
| 4×4096 | 27.1 ms | 45.3 ms | **30.6 ms** | +13% | **-32%** |

### 4.3 三个关键发现

1. **融合是 v2 的全部价值**:同 dtype 下(v1 vs v2),端到端降 19~36%,与微基准 1.6~4.5× 的方向一致;端到端增益被 ~20ms 的 host 固定开销稀释。
2. **不饱和形状下 v2 ≈ bf16 或略慢**:1×2048 慢 20%——program 数只有 8,无法打满 GPU;bf16 靠 flash-attn 的 split-KV + tensor core,这是 v2 的明确短板。
3. **饱和形状下 v2 大胜(-49%),但赢在容量不在 kernel**:16×1024 需 64 blocks,bf16 池只有 71 → 逼近容量,序列反复抢占-重算(TPOT 59.5ms);int8 池 142 blocks → 无压力(30.2ms)。**这是"容量 ×2"收益的端到端实证**,也说明 int8 KV 的价值主张应表述为"高并发/长上下文下的吞吐与稳定性",而非"单请求延迟"。

---

## 5. 限制与后续

### 5.1 已知限制

- 仅 decode;prefill 仍走 v1 materialize(占比小)
- 无 split-KV:低 batch 时 program 数 = B×Hkv 不足
- 无 tensor core:QK/PV 用 fp32 标量运算
- 仍要求 `enforce_eager`(索引形状随数据变化;解法见方案 §8.1 固定上界)
- 未做 CUDA graph 兼容、未做 TP/PD

### 5.2 下一步(按收益排序)

1. **split-KV**(num_splits=4~8 + 二次归约):把低 batch 的 program 数放大 4~8×,直击 1×2048 的 11 GB/s
2. **SMEM 分级 + `tl.dot`**:K/V 先用 SMEM 暂存,QK/PV 用 tensor core(int8→bf16 后 dot)
3. **scale 预取**:每 block 的 scale 向量只需一次加载,当前每行重复载入
4. 固定上界索引 → 解锁 CUDA graph
5. prefill 融合 kernel(varlen int8)

---

## 6. 双 die 架构适配分析(设计推演,未实测)

> 本节针对国产 LPU 的双 die 结构(每卡两 die,die 间高带宽互联)。**未在真实硬件验证**,作为方案设计输入与面试讨论素材。

### 6.1 切分方式:按 kv head 切,而不是按 token 切

| 方案 | 优点 | 缺点 | 建议 |
| --- | --- | --- | --- |
| **按 head 切**(die0 管 heads 0..H/2-1) | 两 die 各自独立完成量化/反量化与 attention,**无跨 die 依赖**;与 TP 语义一致 | 每个 die 只算一半 head,需汇总输出 | ✅ 首选 |
| 按 token 切(块级交替) | 负载均衡简单 | 每个 head 都要跨 die 读 KV → die 间流量大 | ❌ |
| 按层切 | 无跨 die 依赖 | 流水线气泡,与 attention 并行度无关 | 仅 PP 场景 |

按 head 切时:每个 die 的 KV cache 形状 `[2, layers, blocks, block_size, Hkv/2, D]`,scale 同理 `[..., Hkv/2]`——**scale 的 head 维必须与 KV 的 head 维同步切分**,否则反量化错位。

### 6.2 双 die 上的数据流

```
量化(写入):q/k/v 计算 → per-die 写入各自 head 分片 + 各自 scale   (无跨 die 同步)
读取(decode):die i 读自己的 int8 KV → die 内反量化/attention → 输出 [B, Hq/2, D]
汇总:两 die 的 attention 输出拼成 [B, Hq, D] → o_proj(或 P2A combine 时合并)
```

关键点:**量化与反量化都在 die 内完成,跨 die 只需一次输出汇总**——这正是按 head 切的收益。若与你们 A2P/P2A 的 packed layout 结合,int8 KV 只改变"字节数",不改变 token/metadata 的对应关系。

### 6.3 双 die 特有的注意点(与单 die 的差异)

| # | 点 | 说明 |
| --- | --- | --- |
| 1 | **metadata 双份** | block_table / slot_mapping / rank_shift 在两 die 各一份(与 A2P 现有做法一致);两 die 必须用**同一份逻辑映射**,否则 KV 与 scale 对位错误 |
| 2 | **stride/padding 对齐** | int8 使每 token 的 KV 行宽减半,若硬件要求 64B/128B 对齐,行宽可能落到对齐边界附近 → 需要显式 pad,并让 scale 行宽也对齐 |
| 3 | **scale 的物理位置** | scale 是 fp16/bf16,若与 int8 KV 打包在同一 buffer,要注意混合 dtype 的 stride 计算;建议独立 tensor 但同 slot 索引(与单 die 实现一致) |
| 4 | **die 间 KV 传输(如发生)** | 若某些并行形态导致 KV 跨 die(如 token 切分),int8 让传输量减半;但**必须连同 scale 一起传**,否则对端无法反量化 |
| 5 | **两 die 量化参数一致性** | 若用静态 scale,两 die 必须用同一组校准参数(或各自独立校准并在汇总时各自反量化——前者更简单) |
| 6 | **写入带宽** | 双 die 各自写自己的分片,量化 kernel 的 reduce(逐 head absmax)只在 die 内,不引入跨 die 同步 |

### 6.4 与 A2P/P2A 的协同(简历叙事连接点)

- A2P/P2A 负责 MoE 边界的 token 分发/归并;int8 KV 作用于 attention 侧缓存。两者共享同一套"**分片布局 + metadata 生命周期**"约束
- int8 KV 对 MoE 通算融合的间接收益:KV 字节减半 → 同等显存可放更多序列 → **A2P/P2A 的 token 规模上升**,通算融合的摊薄效应更明显
- 面试可讲:"在双 die 上我做的是把 KV 量化布局与既有的 packed layout、metadata 复制策略对齐,保证两 die 各自本地完成量化/反量化,跨 die 只留输出汇总"

### 6.5 需要在真实硬件验证的清单

- [ ] 按 head 切分后,两 die 输出拼接与单 die 结果对数(cosine ≥ 0.999)
- [ ] int8 行宽改变后,硬件对 stride/对齐的要求(64B/128B)是否需额外 pad
- [ ] scale 与 KV 打包/分离两种布局的读写带宽实测
- [ ] 双 die 并发写入时,量化 kernel 的 die 内 reduce 是否成为瓶颈
- [ ] PD 分离下传输带 scale 的端到端对数

---

## 7. 复现

```bash
git switch feat/int8-kv-fused
# 数值单测(必须 PASS)
python tools/test_int8_attn.py
# kernel 微基准(三后端 × 6 形状)
python tools/microbench_attn.py
# 端到端 TPOT
BATCH=8 SEQ=1024 BACKEND=tri python tools/bench_int8_attn.py
BATCH=8 SEQ=1024 BACKEND=mat python tools/bench_int8_attn.py
BATCH=8 SEQ=1024 BACKEND=bf16 python tools/bench_int8_attn.py
# 三后端一致性
KV_MODE=int8 KV_BACKEND=triton python tools/kv_backend_check.py
```

## 8. 简历表述(按你的定位:特色往"国产双 die + KV 量化"靠,但守住诚实边界)

**推荐(两行)**:
> **int8 KVCache 量化(个人项目 / nano-vllm)**:设计并实现 int8 KV 存储与**融合反量化的 decode attention Triton kernel**(按 KV head 分组、fp32 online softmax、与 torch 参考实现 bit-exact);在 3060 Ti 上同 dtype 端到端 TPOT 降 19~36%,容量 ×2 使高并发场景 TPOT 降 49%;**针对国产 LPU 双 die 结构设计按 head 切分的 KV/scale 布局,量化与反量化在 die 内完成,跨 die 仅保留输出汇总**(设计推演,待硬件验证)。

**面试话术**:先讲"为什么 int8:国产芯片缺 fp8 算力、KV 是访存瓶颈";再讲"v1 物化反量化的回退是实测出来的,由此推 v2 融合";最后讲双 die 布局与 A2P/P2A 的 metadata 一致性约束——三段递进,每段都有实测或明确的机制依据。

**不要写**:LPU 上的具体吞吐百分比(未实测)、"双 die 优化"确凿结论(用"设计/预留适配"表述)。

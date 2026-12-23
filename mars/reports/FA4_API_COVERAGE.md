# FA4-on-Mars API 覆盖文档

> `flash_attn_4_mars` 包（`fa4/flash_attn_4_mars/`）的 API 覆盖清单：支持项
> （含签名约束与验证方式）与不支持项（含原因与门禁行为）。kernel 实现背景见
> [fa4/README.md](../../fa4/README.md) 与 [DESIGN.md](../../DESIGN.md)；
> 性能实测见 [FA4_PERFORMANCE.md](FA4_PERFORMANCE.md)。
> 门禁验证：`mars/tests/test_fa4_mars.py`（gate 用例 + 全矩阵对拍）。

## 0. 覆盖速览

| 维度 | 状态 |
|---|---|
| 公开 API（支持） | `flash_attn_func` / `flash_attn_varlen_func` / `flash_attn_qkvpacked_func` / `flash_attn_combine`（4 个） |
| 文档化 stub | `get_scheduler_metadata`（NotImplementedError + 原因） |
| 门禁拒绝（附原因） | qv / learnable_sink / score_mod(_bwd) / mask_mod / aux_* / block_sparse_* / pack_gqa / num_splits>1 / scales(fp8) / config / gather_* / page_table / seqused_*（13 类） |
| 前向 no-op 接受 | `deterministic`（仅影响 backward，本包无前向影响） |
| dtype | fp16 / bf16（fp32/fp8 无 MMA atom，拒绝） |
| head_dim | 16 的倍数（验证 64 / 128；Dv≠Dq 拒绝） |

**门禁原则**（继承 mars_hctlass_dsl）：不支持的参数/特性抛
`NotImplementedError`/`ValueError`/`BackendFeatureError` 并附具体原因，
绝不静默丢弃或错误编译。

## 1. 支持的 API

### 1.1 `flash_attn_func(q, k, v, ...)` — 稠密前向

| 参数 | 支持状态 | 约束 / 语义 |
|---|---|---|
| `q, k, v` | ✅ | `[B, S, H, D]`（k/v 可带不同 S 作交叉注意力）；fp16/bf16 同 dtype；设备张量；末维连续（stride(-1)==1）；任意 stride（batch/head/row 三维 stride 传入 kernel，支持 `[B,S,H,D]` 与 `[B,H,S,D]` 布局） |
| `softmax_scale` | ✅ | 默认 `1/√D`；fp32 标量 |
| `causal` | ✅ | 上三角掩码 + **KV 块跳过**（全掩码块不计算）；窗口偏移 `off = sk - sq` 下的因果（`gc > gr + off` 掩码） |
| `window_size` | ✅ | FA4 语义：query i 看 key `[i + off - left, i + off + right]`；None/-1 = 无界；`(-1, 0)`/`(None, 0)` 解析为 causal；负值为偏移（如 `(3, -2)` = `[i-3, i-2]`）；越界值按 FA4 `_clamp_local_window` 钳制 |
| `softcap` | ✅ | `>0` 时 `s' = softcap·tanh((raw·scale)/softcap)`（FA4 顺序：先 scale 后 score-mod），随后 softmax 不再额外 scale；LSE 亦基于变换后分数 |
| `return_lse` | ✅ | 自然对数 logsumexp，fp32，稠密 `[B, H, Sq]`；全掩码行 = `-inf` |
| GQA（Hkv < Hq） | ✅ | `Hq % Hkv == 0`；q-head h → kv-head `(h·Hkv)//Hq` |
| 任意 S | ✅ | 行守卫装载 + `gc >= sk` 掩码 + 输出谓词（验证 S=100/192 等尾块） |
| `deterministic` | ✅（no-op） | 前向确定性不受影响（该旗标仅作用于 backward） |
| 空序列 | ✅ | Sq=0 → 零输出（不启动）；Sk=0 → O=0、LSE=-inf（kernel 早退路径） |

### 1.2 `flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, ...)` — 变长前向

| 参数 | 支持状态 | 约束 |
|---|---|---|
| `q, k, v` | ✅ | `[total_q, H, D]` / `[total_k, Hkv, D]`；fp16/bf16；末维连续 |
| `cu_seqlens_q/k` | ✅ | int32 `[B+1]` 设备张量；与 dense 共享同一 kernel 二进制（设备侧 null 判断选路径） |
| `max_seqlen_q/k` | ✅（必填） | grid 尺寸用（grid.x = ceil(max_seqlen_q/BM)，逐 batch 早退） |
| `causal` / `window_size` / `softcap` / `softmax_scale` / `return_lse` | ✅ | 同稠密语义；窗口偏移按 batch：`off_b = sk_b - sq_b`；LSE `[H, total_q]`（FA4 布局） |
| `page_table` / `seqused_q/k` | ❌ | 分页 KV / 部分使用长度未入 codegen（门禁拒绝） |

### 1.3 `flash_attn_qkvpacked_func(qkv, ...)` — 打包 QKV

`qkv [B, S, 3, H, D]`（末维连续）→ strided view 解包（`qkv[:, :, 0/1/2]`，
零拷贝）→ `flash_attn_func`。其余参数同稠密。

### 1.4 `flash_attn_combine(out_partial, lse_partial, ...)` — split 合并

纯 torch 实现（上游语义；本包 kernel 不分 split，供外部分 split 结果合并）：
`out_partial (ns, B, S, H, D)` 或 `(ns, total_q, H, D)`（varlen）；
`lse_partial (ns, B, S, H)` 或 `(ns, H, total_q)`（fp32，自然对数）。
逐行合并：`m = max_s lse_s`；`S = Σ exp(lse_s - m)`；`lse = m + log S`；
`out = Σ exp(lse_s - lse)·out_s`；全 -inf 行 → out=0、lse=-inf。
返回 lse 遵循 FA4 约定：稠密 `(B, H, S)`（(B,S,H) 物理布局的转置 view）、
varlen `(H, total_q)`。支持 `out`/`out_dtype`/`cu_seqlens`/`seqused`/
`virtual_batch_idx`/`return_lse`。

### 1.5 `get_scheduler_metadata(...)` — 文档化 stub

抛 `NotImplementedError`：split-KV 调度（num_splits>1）与 persistent varlen
tile scheduler 未实现，无元数据可产（诚实失败优于伪造张量）。

## 2. 不支持的 API / 特性（含原因）

### 2.1 硬件/ISA 级（Mars GPU 不具备）

| 特性 | 原因 |
|---|---|
| fp8（e4m3/e5m2）QK/V、`scales`（TensorwiseScales/BlockScales） | htcore1000/1500 无 fp8 MMA 内核（仅更新代际有）；backend 门禁拒绝 |
| TMA / wgmma / mbarrier / cluster / cp.async / PDL | 硬件无对应单元（DESIGN.md §4）；FA4 SM90/SM100 路径在 Mars 上不可表达 |

### 2.2 算法级：codegen 未实现（门禁拒绝 + 原因）

| 特性 | 原因 |
|---|---|
| `qv`（MLA absorbed-MQA，head_dim_v ≠ head_dim） | 需要独立 V head-dim 通路（acc_O/smemVT 按 Dv 扩展）；未入 codegen |
| `learnable_sink` | 每头额外 softmax logit（sink 校正）未入 codegen |
| `score_mod` / `score_mod_bwd` / `mask_mod` | 自定义 score/掩码函数未入 codegen（softcap 覆盖上游 softcap score-mod 路径；causal/window 覆盖内建掩码） |
| `aux_tensors` / `aux_scalars`（FlexAttention） | 未实现 |
| `block_sparse_tensors(_bwd)` | 块稀疏未实现 |
| `pack_gqa` | GQA 头打包未实现；**原生 GQA（Hq≠Hkv）无需打包即支持** |
| `num_splits > 1`（split-KV） | kernel 不分 split；`flash_attn_combine` 可供外部分 split 合并 |
| `page_table` / `seqused_*`（varlen） | 分页 KV / 部分使用长度未入 codegen |
| `gather_kv_indices` / `gather_bwd_*` | 未实现 |
| `config`（显式 FwdConfig） | 不暴露显式 config；tile 配置内部选择（FA4_TILE_* 环境变量供基准测试） |
| **backward**（`FlashAttnFunc.backward` 等） | 前向包；FA4 backward 为独立 kernel 族（sm80/sm90/sm100 三套），未移植 |

### 2.3 配置空间硬约束

| 约束 | 原因 | 违反时 |
|---|---|---|
| dtype 仅 fp16/bf16 | fp32/fp8 无 fp32-累加 MMA atom | `ValueError` / `BackendFeatureError` |
| `head_dim % 16 == 0` | 16×16×16 MMA K 粒度 | `ValueError` |
| `tile_m == 16·num_warps` | TiledMMA M-band 布局 | `BackendFeatureError`（内部配置） |
| KV/Q tile chunk 整除 kNThreads | 寄存器预取缓冲按线程展开 | `BackendFeatureError`（内部配置） |
| smem ≤ 64KB（Q + stages·(K+Vᵀ)；P 在寄存器） | 硬件上限；D=128 时 2-stage 超预算 → 自动 1-stage | 自动降级 / `BackendFeatureError` |
| `Hq % Hkv == 0` | GQA 映射 `(h·Hkv)//Hq` | `ValueError` |
| 末维连续（stride(-1)==1） | kernel 内维 stride=1 假设 | `ValueError` |

## 3. 验证状态（真机 2026-12-23，**47/47 PASS**）

| 项 | 方式 | 结果 |
|---|---|---|
| 稠密 fp16/bf16 × D64/D128 × causal/非 causal × S 尾块 | `test_fa4_mars.py` vs fp32 参考 | PASS（fp16 ≤1e-3 / bf16 ≤6e-3） |
| LSE（稠密/varlen） | vs `torch.logsumexp` | PASS（≤1e-6） |
| 滑窗 / softcap / GQA / 交叉注意力 / qkvpacked | vs fp32 参考（对应语义） | PASS |
| varlen（多 batch 变长 + LSE + GQA + softcap） | vs 逐 batch 稠密参考 | PASS |
| combine（合成 3-split） | vs 全注意力 fp32 参考 | PASS（O 3.6e-7 / LSE 4.8e-7） |
| 门禁（13 类拒绝 + deterministic 接受） | gate 用例断言异常类型/消息 | PASS（7 gate 用例） |

> 诚实声明：只列**已真机验证**项；未验证项一律按不支持处理。
> 完整 47 项明细与逐项 max|diff| 见 `FA4_PERFORMANCE.md` 与测试脚本输出。
# 算子覆盖清单 — mars-hctlass-dsl

> 覆盖类别：算子（DSL codegen 可生成并真卡验证的 kernel 形态）。
> 口径：以「codegen 产出面」为分母——支持 = 生成 → htcc 编译 → 真卡对拍通过；
> 不支持 = 门禁拒绝（硬件级/roadmap，带原因，绝不静默接受）。
> 逐项数据见 [PERFORMANCE.md](PERFORMANCE.md) 与 [AGENTS.md](../../AGENTS.md) §3；
> 测试代码 `mars/tests/`（可复现）。

**覆盖率：2/11 = 18%**（支持 2 类 kernel 形态；不支持 9 项 roadmap/硬件门控。
v1 为正确性优先基线——性能上限 FA2 级，流水优化路线图见 DESIGN.md §8。）

## 支持清单（2）

| 算子 | 说明 | 验证 |
|---|---|---|
| tiled NT-GEMM（`GemmNT` / `emit_gemm_nt_cu`） | `C[M,N]=A[M,K]·B[N,K]^T`，fp16/bf16 输入 + fp32 累加；tile_m==16·num_warps、tile_k=32 精确平铺 | 手写参考 6/6（vs fp32 torch rel ~3e-4）；DSL 端到端 fp16+bf16 18/18 内；扩展 128×128×32/8w ≤3.1e-2；性能 21.9/22.1 TFLOPS @4096³ |
| attention forward（`AttentionForward` / `emit_attention_fwd_cu`） | `O=softmax(QKᵀ·scale)·V`，online softmax + fp32 累加；dense（causal + non-causal），head_dim 16 的倍数 | D=64 全矩阵 8/8（S=64–256 含多块，≤1e-3）；扩展 D=128 / BN=128 / BM=128·8w 12/12（≤1.0e-3）；性能 D=64 最佳 3.5–3.6 TFLOPS |

## 不支持清单（9，含原因；逐项见 API_COVERAGE.md §3.1/§3.2）

| 项 | 原因 |
|---|---|
| varlen | codegen 未实现（roadmap：算法可表达，htcore 有对应惯用法）——门禁带原因拒绝 |
| paged_kv | 同上（roadmap） |
| dropout | 同上（roadmap） |
| softcap | 同上（roadmap） |
| pack_gqa | 同上（roadmap） |
| split_kv | 同上（roadmap） |
| local（sliding window） | 同上（roadmap） |
| LSE 输出 | 同上（roadmap） |
| backward | 同上（roadmap；当前仅 forward） |

> 硬件级门控（不计入算子分母，属特性面）：TMA / wgmma / mbarrier / cluster /
> cp_async / PDL / FP8 —— Mars 硬件不具备或不支持，编译期 `BackendFeatureError`
> 诚实拒绝（详见 API_COVERAGE.md §3.1）。

# 函数 API 覆盖清单 — mars-hctlass-dsl

> 覆盖类别：函数 API（`mars_hctlass_dsl` 包 `__all__` 公开名）。
> 完整签名级说明、参数约束与 hctlass/cute 映射见 [API_COVERAGE.md](API_COVERAGE.md)
> （本清单为其覆盖速览，逐项原因以该文件为准）。
> 门禁行为由 `mars/tests/test_gates.py` 验证（105/105，本地 + 真卡）。

**覆盖率：24/50 = 48%**（支持 24 个公开 API；不支持 26 项 = 硬件级 7 + 算法 roadmap 9 +
FA4 CuTeDSL 刻意不暴露 10。配置空间硬约束 6 类为参数约束，不计入分母。）

## 支持清单（24 个公开名，`__all__` 全量；真卡验证）

按模块分组（逐项签名/约束/映射详见 [API_COVERAGE.md](API_COVERAGE.md) §2；
公开名计数以顶层 `__all__` 的 24 个为准）：

- **`backend.py` — backend trait 层**：`BackendFeatureError`、`MmaAtomSpec`、`Backend`、
  `MarsBackend`、`NvidiaCuteBackend`、`get_backend`、`Backend.mars`、`Backend.nvidia_cute`
- **`dsl.py` — CuTeDSL 风格描述面**：`DType`、`Tensor`、`TiledMMASpec`、`TiledCopySpec`、
  `KernelSpec`、`can_implement_attention`
- **`codegen.py` — C++ 生成器**：`emit_gemm_nt_cu`、`emit_attention_fwd_cu`
- **`runtime.py` — 编译/启动桥**：`CompileError`、`MarsCompileConfig`、`compile_local`、
  `load_launcher`、`LocalMarsRuntime`、`RemoteMarsRuntime`
- **`kernels/` — kernel 规格与句柄**：`GemmNT`、`GemmNTHandle`、`AttentionForward`、
  `AttentionForwardHandle`、`CompiledKernel`

验证：tiled NT-GEMM 6/6、attention fwd D=64 全矩阵 8/8、demo_dsl 18/18、
扩展配置 12/12、门禁 105/105（数据见 [AGENTS.md](../../AGENTS.md) §3 与
[PERFORMANCE.md](PERFORMANCE.md)）。

## 不支持清单（26，含原因；详见 API_COVERAGE.md §3）

| 类别 | 数量 | 项与原因 |
|---|---|---|
| 硬件级（诚实拒绝） | 7 | TMA / wgmma / mbarrier / cluster / cp_async / PDL / FP8 —— Mars 硬件不具备或不支持（`capabilities()` 全 False；编译期 `BackendFeatureError`，绝不静默错误编译） |
| 算法级（roadmap 拒绝） | 9 | varlen / paged_kv / dropout / softcap / pack_gqa / split_kv / local / LSE / backward —— 算法可表达但当前 codegen 不生成（带 `[roadmap: ...]` 原因拒绝） |
| FA4 CuTeDSL 刻意不暴露 | 10 | 无硬件对应或不在 codegen 路径（有意裁剪，见 API_COVERAGE.md §3.4） |

# AGENTS.md — mars-hctlass-dsl

> 面向 AI agent 与开发者：本仓库是什么、架构、如何构建验证、已知限制。完整设计见
> [DESIGN.md](DESIGN.md)（419 行，含 op 映射表与路线图）。

## 1. 仓库概述

- **项目**：`mars-hctlass-dsl` —— 面向 Mars HTHPCC（hpcc）栈的 kernel DSL（CuTeDSL 风格
  Python 接口 → backend trait 层 → `hctlass`/C++ `cute` → `htcc` 编译）。
- **定位**：FlashAttention-4（CuTeDSL）向 Mars 栈适配的**设计 + 可运行原型**。
- **目标栈**：Mars HTHPCC（hpcc），GPU 架构 htcore1000/1500（64-lane warp、原生 16×16×16 MMA）。
- **形态**：纯 Python DSL 包（codegen 生成 C++，交 `htcc` 编译）+ 参考 kernel（C++）。

## 2. 架构（详见 DESIGN.md）

```
DSL (CuTeDSL 风格 Python)
  → MarsBackend trait 层（warp=64、MMA atom 目录、copy atom、pipeline=smem_multistage_sync；
     TMA/wgmma/mbarrier/cluster/cp_async/fp8 → 编译期 BackendFeatureError 诚实拒绝）
  → C++ codegen（SDK cute + hctlass 惯用法，与 442 个 FA2-Mars kernel 同源）
  → htcc -x hpcc → .so → ctypes + torch stream 启动
```

核心文件：`prototype/mars_hctlass_dsl/{backend,dsl,codegen,runtime}.py`。
文档：[mars/reports/API_COVERAGE.md](mars/reports/API_COVERAGE.md)（API 覆盖 + 门禁表）、
[mars/reports/PERFORMANCE.md](mars/reports/PERFORMANCE.md)（真机性能实测）。

## 3. 构建 / 验证 / 验证状态

- DSL 包为纯 Python；参考 kernel 用 `htcc -x hpcc` 编译（Mars HTHPCC SDK）。
- 门禁套件（无需 GPU，任何机器可跑）：`prototype/mars_kernel_tests/test_gates.py`。
- 真卡验证脚本：`prototype/mars_kernel_tests/{test_gemm_v1.py, test_attn_v1.py,
  test_dsl_configs.py, bench_v1.py}`；端到端：`prototype/demo_dsl.py`；性能：
  `prototype/bench_dsl.py`。测试代码副本在 `mars/tests/`（与 `prototype/mars_kernel_tests/`
  同源，可复现入口）；移植新增统一目录 `mars/`（PROMPT.md / DEPS.md / reports/（含
  charts/ 与五类覆盖清单）/ tests/ / scripts/）。
- 验证状态（真卡，2026-12-23）：
  - 手写参考：tiled NT-GEMM **6/6 PASS**（vs fp32 torch，rel ~3e-4）；attention fwd
    D=64 causal+非 causal **全矩阵 8/8 PASS**（S=64–256 含多块，≤1e-3）。
  - DSL 端到端 `demo_dsl.py`：**18/18 PASS**——门禁矩阵（7 硬件拒绝 + dense/causal
    接受 + 6 roadmap 拒绝 + 10 can_implement 用例）+ fp16/bf16 GEMM（M128³）+
    fp16/bf16 attention（D=64，S∈{64,128,192,256}，causal+非 causal，≤2e-2；bf16
    按相对误差 <2e-2 判——bf16 8-bit 尾数输出舍入 ~2^-8，绝对阈会误报）。
  - DSL 扩展配置 `test_dsl_configs.py`：**12/12 PASS**——GEMM 128×128×32/8w
    （M256N256K384 ≤3.1e-2）；attention D=128（≤1.0e-3）、BN=128（≤8.8e-4）、
    BM=128/8w（≤7.4e-4）。
  - 门禁套件：**105/105 PASS**（本地 Python + Mars 各一遍）。
  - 性能（`bench_dsl.py` / `bench_v1.py`，详见 mars/reports/PERFORMANCE.md）：GEMM 最佳
    21.9（fp16）/22.1（bf16）TFLOPS @4096³（9.2% 峰值 239；hcBLAS 参考 192–195）；
    attention D=64 最佳 3.5–3.6 TFLOPS（1.5%）；DSL codegen vs 手写 ±3%（开销 ≈0）。
  - GPU 纪律：测试前 `ht-smi` 确认卡空闲（曾被邻居 tileops 任务占用 GPU 1 → 改用
    空闲卡）；测试后确认 Process 段 `no process found`。

## 4. 已知问题与规避（e2e bring-up 实证）

DSL codegen 路径首次真机编译（demo_dsl.py）暴露 3 个静态检查漏掉的真 bug（均已修复
并复验；记录以免回归）：

1. **traits 几何仅作模板参数**：`GemmTraits/AttnFwdTraits` 的 kernel body 经
   `Traits::kBlockM` 等访问几何，但模板参数不能经特化限定名访问 → 4×`no member
   named` 编译错误。规避：几何暴露为 `static constexpr` 成员（模板参数改名 BM_/BN_/...）。
2. **const float + 设备端 memcpy 传 scale**：`const float scale_log2; memcpy(...)`
   在 `__global__` 里非法（const 默认初始化 + hckl 设备 memcpy 不接受 float*）。
   规避：launcher 直接以 `float` 形参传 scale（ctypes 侧本就是 c_float）。
3. **自引用初始化**：`auto smem_thr_copy_P = smem_thr_copy_P.get_thread_slice(...)`
   （应为 `smem_tiled_copy_P`）→ auto 推导自引用错误。规避：改为 tiled copy 变量。

教训：codegen 输出「与手写 kernel 逻辑一致」的静态比对不等于可编译；**首次真机
编译必须跑通至少一个 GEMM + 一个 attention 配置**再扩展。

另：bf16 GEMM 的正确性判据须用**相对误差**（输出舍入 ~2^-8 相对；M128³ 实测
max|diff|≈0.12 ≈ 1 ulp@|C|~32–47，绝对阈 5e-2 会误报 FAIL）。

## 5. 已知限制 / 能力边界

1. **性能上限为 FA2 级**：Mars 无 wgmma 异步流水 / TMA / mbarrier / warp-specialization /
   cluster；FA3/FA4 级特性硬件不可实现（DESIGN.md §1、§5 逐项核算）。当前 v1 实测：
   GEMM 9.2% 峰值（单级同步 copy 循环）；attention 1.5% 峰值（标量 guarded 装载 +
   单级 staging + P smem 往返）——FA2 级 30–50% 区间需 P2 流水优化（2-stage KV ring +
   `gemm_prefetch_lds` 预取 + byte-perm P→A + 向量化装载）。
2. **fp8 无内核**（htcore1000/1500 gated；backend 拒绝）；输入 dtype 仅 fp16/bf16
   （fp32 无 MMA atom；fp32 仅累加/存储）。
3. **head_dim / tile 须 16 的倍数**（MMA atom 粒度）；attention `tile_m == 16*num_warps`
   （TiledMMA M-band 布局）；GEMM 当前仅 `tile_m == tile_n == 16*num_warps` 且
   `tile_k == 32`（gmem tiled-copy 精确平铺不变量；矩形 tile / 其他 K 步长 = roadmap），
   且 M/N/K 须为 tile 整数倍（v1 无尾块谓词：M/N 非整→C 越界写、K 非整→A/B 越界读）。
   attention 无尾块问题（guarded 装载 + 输出谓词，S 任意值已验证）。
4. **varlen / paged_kv / dropout / softcap / pack_gqa / split_kv / local / LSE /
   backward 未实现**：门禁带 roadmap 原因拒绝（`BackendFeatureError` /
   `can_implement_attention` 返回 False+reason），绝不静默接受。完整清单与原因：
   mars/reports/API_COVERAGE.md §3。
5. `RemoteMarsRuntime` 需调用方提供 host（或 `MARS_HOST` 环境变量）；不含任何硬编码端点。
6. 共享机器性能测量有 run-to-run 波动（单次测量口径；非单调点已在 mars/reports/PERFORMANCE.md
   标注）；正式调优对比须固定时钟 + 多轮中位数。

## 6. 相关技能

- `mars-hpcc-gpu-specs`：Mars GPU 规格与 MMA 能力矩阵（16×16×16、warp 64）。
- `mars-hpcc-flash-attn-3` / `mars-hpcc-flash-attention`：FA3/FA2 Mars 栈（本 DSL 的 kernel 目标）。
- `mars-hpcc-dev-cpp`：Mars C++ 编程（htcc、hctlass、cute）。
- `mars-hpcc-github`：发布规范（README/AGENTS/commit/审计）。
- `mars-hpcc-deepjit`：htcore MMA 循环峰值基线（239 TFLOPS bf16/fp16 实测出处之一）。

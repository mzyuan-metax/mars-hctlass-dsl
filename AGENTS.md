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

## 3. 构建 / 验证

- DSL 包为纯 Python；参考 kernel 用 `htcc -x hpcc` 编译（Mars HTHPCC SDK）。
- 真卡验证脚本：`prototype/mars_kernel_tests/{test_gemm_v1.py, test_attn_v1.py}`。
- 端到端 demo：`prototype/demo_dsl.py`（codegen → htcc → GPU → torch 对拍）。
- 验证状态（真卡，2026-12-22/23）：tiled NT-GEMM **6/6 PASS**（vs fp32 torch，rel ~3e-4）；
  attention fwd D=64 causal+non-causal **全矩阵 8/8 PASS**（S=64–256 含多块，≤1e-3）。

## 4. 已知限制 / 能力边界

1. **性能上限为 FA2 级**：Mars 无 wgmma 异步流水 / TMA / mbarrier / warp-specialization /
   cluster；FA3/FA4 级特性硬件不可实现（DESIGN.md §1、§5 逐项核算）。
2. fp8 在 htcore1000/1500 无内核（backend gate 拒绝）；head_dim 须为 16 的倍数（MMA atom 约束）。
3. D=128 / bf16 / varlen 档位、FA4 API 面为路线图后续项（DESIGN.md §8）。
4. `RemoteMarsRuntime` 需调用方提供 host（或 `MARS_HOST` 环境变量）；不含任何硬编码端点。

## 5. 相关技能

- `mars-hpcc-gpu-specs`：Mars GPU 规格与 MMA 能力矩阵（16×16×16、warp 64）。
- `mars-hpcc-flash-attn-3` / `mars-hpcc-flash-attention`：FA3/FA2 Mars 栈（本 DSL 的 kernel 目标）。
- `mars-hpcc-dev-cpp`：Mars C++ 编程（htcc、hctlass、cute）。
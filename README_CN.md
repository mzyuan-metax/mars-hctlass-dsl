# mars-hctlass-dsl

[English](README.md)

## 1. 概述

`mars-hctlass-dsl` 是一个面向 **Mars HTHPCC（hpcc）** 计算栈的 kernel DSL 设计与原型：用
CuTeDSL 风格的 Python 接口表达 tile 级 GEMM / flash-attention kernel，经 **backend trait 层**
下降到 Mars SDK 的 `hctlass`（CUTLASS 移植）+ C++ `cute` 端口，再由 `htcc` 编译为可在 Mars GPU
（64-lane warp、原生 16×16×16 MMA）上运行的 kernel。

本仓库是 **FlashAttention-4（CuTeDSL 实现）向 Mars 栈适配** 的设计与可运行原型：完整分析
上游 CuTeDSL 编译管线、提炼 ROCm composable_kernel 的后端抽象模式，并给出在 Mars 硬件约束
下可行的落地架构。详细设计见 [DESIGN.md](DESIGN.md)。

> 设计参考：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) 的
> `flash_attn/cute/`（CuTeDSL）与 [ROCm/composable_kernel](https://github.com/ROCm/composable_kernel)
> 的后端 trait 模式。本仓库为原创设计与原型代码。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 原型（P0/P1） | 设计与可运行原型：backend trait 层 + GEMM/attention codegen + 真卡验证 |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md)；本节只记上游版本，
> README 全文不出现 SDK 版本号。

## 2. 特性

**已实现 / 已验证**：
- **backend trait 层**（`MarsBackend`）：warp=64、MMA atom 目录、copy atom、
  `pipeline=smem_multistage_sync`；**两层门禁**——硬件能力（`capabilities()`）与 codegen
  接受面（`codegen_features`）；对 TMA / wgmma / mbarrier / cluster / cp_async / fp8 等
  Mars 硬件不具备或不支持的特性做**编译期诚实拒绝**（抛 `BackendFeatureError`，绝不静默
  错误编译）；varlen / paged_kv 等算法 roadmap 特性带原因拒绝。
- **C++ codegen**：生成针对 SDK `cute`+`hctlass` 的 kernel 源码，经 `htcc -x hpcc` 编译为
  `.so`，ctypes + torch stream 启动；实测 codegen 相对手写 kernel 开销 ≈ 0（±3%）。
- **参考 kernel（真卡验证）**：tiled NT-GEMM **6/6 正确**（vs fp32 torch，rel ~3e-4）；
  attention forward（D=64，causal + non-causal，S=64–256 含多块）**全矩阵 8/8 通过**。
- **DSL 端到端（真卡验证）**：`demo_dsl.py` 全链路 **18/18 通过**；扩展配置 **12/12 通过**；
  门禁套件 `test_gates.py` **105/105**（本地 + 真卡）。
- **API 覆盖文档**：[mars/reports/API_COVERAGE.md](mars/reports/API_COVERAGE.md)——
  **24 个公开 API**（签名级说明 + 参数约束 + hctlass/cute 映射）；不支持清单含原因 +
  特性矩阵 + 能力门禁表。
- **FA4 API 包 `fa4/`（真机验证）**：`flash_attn_4_mars` —— FlashAttention-4
  公共 API（`flash_attn_func` / `flash_attn_varlen_func` / `flash_attn_qkvpacked_func` /
  `flash_attn_combine`）在 Mars GPU 上的**独立 kernel 实现**（hctlass/cute + htcc，
  不路由 FA2/厂商库）：fp16/bf16、D=64/128、causal（KV 块跳过）、滑窗、softcap、
  GQA、LSE、varlen；P→A 寄存器重解释 + Q 常驻 + 向量化装载 + 2-stage KV 环预取。
  真卡 **47/47 PASS**（dense/causal/tail/bf16/D128/LSE/window/softcap/GQA/cross/qkvpacked/
  varlen/combine/gates）；性能最佳 **7.79 TFLOPS**（B1 H8 S2048 D64 dense fp16）。
  详见 [fa4/README.md](fa4/README.md)、
  [mars/reports/FA4_API_COVERAGE.md](mars/reports/FA4_API_COVERAGE.md)、
  [mars/reports/FA4_PERFORMANCE.md](mars/reports/FA4_PERFORMANCE.md)。
- 完整设计文档：CuTeDSL 管线分析、ROCm 后端模式、op 映射表（19 项）、能力损失核算、路线图。

**能力边界（诚实声明）**：
- 性能上限为 **FA2 级**（Mars 无 wgmma 异步流水 / TMA / mbarrier / warp-specialization /
  cluster）；FA3/FA4 级特性在 Mars 硬件上**不可实现**（设计文档 §1、§5 有逐项核算）。
- 实测（v1 正确性优先基线，详见 [mars/reports/PERFORMANCE.md](mars/reports/PERFORMANCE.md)）：
  GEMM 最佳 **21.9 / 22.1 TFLOPS**（fp16 / bf16，4096³）；attention D=64 最佳
  **3.5–3.6 TFLOPS**（FA2 级 30–50% 区间需 P2 流水优化）。
- bf16 / D=128 / 更大 tile 已验证；varlen / paged_kv / backward / LSE 等未实现（门禁拒绝
  并给出原因；路线图见 DESIGN.md §8）。

## 3. 功能

核心能力：
- DSL 描述 → 门禁检查 → C++ codegen → `htcc` 编译 → GPU 装载 → torch 对拍的端到端链路
- 本地（`LocalMarsRuntime`）与 ssh 控制通道（`RemoteMarsRuntime`，无硬编码端点）双运行时
- 特性门禁矩阵（硬件能力 × codegen 接受面 × kernel 规格三层，fail-fast）

**测试覆盖**（项目有什么测什么；逐项数据见 [AGENTS.md](AGENTS.md) §3）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 函数 API | 24/50 | [api-coverage.md](mars/reports/api-coverage.md) |
| 算子 | 2/11 | [ops-coverage.md](mars/reports/ops-coverage.md) |
| FA4 API 子包 | 见 FA4_API_COVERAGE（4 支持 API + 13 类门禁拒绝） | [FA4_API_COVERAGE.md](mars/reports/FA4_API_COVERAGE.md) |

> 命令行参数 / 服务 API / Web 界面：不适用（DSL 库 + 原型，无对应形态）。
> 不支持项与原因（硬件门控/roadmap/有意裁剪）见各清单文件与
> [API_COVERAGE.md](mars/reports/API_COVERAGE.md) §3。

## 4. 提示词

安装与运行提示词（环境检测 → 下载源码 → 编译 → 安装 → 运行 Demo），见
[mars/PROMPT.md](mars/PROMPT.md)。

> 本节不内联提示词正文；完整提示词（规范、精简）在 `mars/PROMPT.md`。

## 5. 编译

原型 kernel 由 `htcc` 编译（Mars HTHPCC SDK）。DSL 包本身为纯 Python（codegen 生成 C++，
再交 `htcc`；demo 流程自动完成）：

```bash
# 生成 kernel 源码（DSL → C++），然后：
htcc -x hpcc -O2 -std=c++17 --compiler-options -fPIC -w \
    -I<SDK cute/hctlass include> src.cpp -o lib.so -shared
```

端到端 demo（codegen → htcc → GPU → torch 对拍）见 `prototype/demo_dsl.py`。

## 6. 验证

```bash
python3 mars/tests/test_gates.py          # 特性门禁套件 105/105（本地无需 GPU）
python3 prototype/demo_dsl.py             # 端到端 18/18（需 Mars GPU）
python3 mars/tests/test_dsl_configs.py    # 扩展配置 12/12（需 Mars GPU）
```

测试条件：`test_gates.py` 本地可跑；其余需 Mars GPU 真卡 + HTHPCC SDK。
测试代码同步存于 `mars/tests/`（源自 `prototype/mars_kernel_tests/`，可一键复现）；
逐项测试数据在 [AGENTS.md](AGENTS.md) §3，覆盖率清单在 [mars/reports/](mars/reports/)。

## 7. 运行（Demo）

```bash
# 本地（Mars 机器上）：DSL → codegen → htcc → 启动 → torch 对拍
python3 prototype/demo_dsl.py

# 性能测量（GEMM/attention TFLOPS + hcBLAS 对照）：
python3 prototype/bench_dsl.py --bf16

# 或控制通道模式（开发机经 ssh 驱动 Mars 机器）：
#   RemoteMarsRuntime(host=..., ...)  # host 由调用方或 MARS_HOST 提供
```

**性能总结**（真机实测）：

**总图（跨实现峰值对比）**——同栈注意力算子峰值 TFLOPS 参照，供本 DSL 目标区间对照：

![attn_peak_comparison](mars/reports/charts/attn_peak_comparison.svg)

1. **DSL GEMM 最佳 21.9 TFLOPS**（fp16）/ **22.1**（bf16），4096³、128×128×32/8w
   ——为 MMA 峰值 239 的 **9.2%**（hcBLAS 同形状 192–195）
2. **DSL attention D=64 最佳 3.5–3.6 TFLOPS**（非 causal）——v1 正确性优先基线
3. **DSL codegen 相对手写 kernel ±3%**（codegen 开销 ≈ 0）
4. **FA4 子包最佳 7.79 TFLOPS**（B1 H8 S2048 D64 dense fp16）；真卡 **47/47 PASS**
5. **FA2 级 30–50% 区间**是 P2 流水优化目标，非当前实测（不夸大）

方法与逐项数据：[mars/reports/PERFORMANCE.md](mars/reports/PERFORMANCE.md) ·
[mars/reports/FA4_PERFORMANCE.md](mars/reports/FA4_PERFORMANCE.md)。
更多图表：[前向速度 vs 序列长度](mars/reports/charts/attn_forward_vs_seqlen.svg) ·
[FA3 版本对比](mars/reports/charts/fa3_versions_comparison.svg)。

## 8. Requirements

**硬件**：Mars GPU（demo/真卡测试；`test_gates.py` 无需 GPU）。

**软件门槛**：HTHPCC SDK ≥ 3.10.2.6（最低版本约束；确切构建版本见
[AGENTS.md](AGENTS.md)）；Python ≥ 3.10。

**关键依赖**（完整精确版本见依赖文件，安装见 `mars/scripts/install_deps.sh`）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch | 2.13（Mars HTHPCC 构建） | 对拍参考与 stream 装载 |
| htcc / cute / hctlass（SDK 组件） | 随 HTHPCC SDK | codegen 产物的编译链与 C++ 库 |
| [flash-attention-mars](https://github.com/mzyuan-metax/flash-attention-mars) | 2.6.3 | 相关仓库：codegen 惯用法参照（442 个 FA2-Mars kernel 同源） |

依赖文件：[mars/DEPS.md](mars/DEPS.md)；安装脚本：
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)（离线感知）。

## 9. Release 情况

设计 + 原型阶段（P0/P1）。版本与发布说明见 [Releases](../../releases)（如适用）。
许可见 [LICENSE](LICENSE)（BSD-3-Clause）。设计参考上游工作：

```bibtex
@inproceedings{dao2022flashattention,
  title   {FlashAttention: Fast and Memory-Efficient Exact Attention with {IO}-Awareness},
  author  {Dao, Tri and Fu, Daniel Y. and Ermon, Stefano and Rudra, Atri and R{é}, Christopher},
  booktitle = NeurIPS, year = {2022}
}
```

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.

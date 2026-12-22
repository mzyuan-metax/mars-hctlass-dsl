# mars-hctlass-dsl

## 概述

`mars-hctlass-dsl` 是一个面向 **Mars HTHPCC（hpcc）** 计算栈的 kernel DSL 设计与原型：用
CuTeDSL 风格的 Python 接口表达 tile 级 GEMM / flash-attention kernel，经 **backend trait 层**
下降到 Mars SDK 的 `hctlass`（CUTLASS 移植）+ C++ `cute` 端口，再由 `htcc` 编译为可在 Mars GPU
（htcore 架构，64-lane warp、原生 16×16×16 MMA）上运行的 kernel。

本仓库是 **FlashAttention-4（CuTeDSL 实现）向 Mars 栈适配** 的设计与可运行原型：完整分析
上游 CuTeDSL 编译管线、提炼 ROCm composable_kernel 的后端抽象模式，并给出在 Mars 硬件约束
下可行的落地架构。详细设计见 [DESIGN.md](DESIGN.md)。

> 设计参考：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) 的
> `flash_attn/cute/`（CuTeDSL）与 [ROCm/composable_kernel](https://github.com/ROCm/composable_kernel)
> 的后端 trait 模式。本仓库为原创设计与原型代码。

## 特性

**已实现 / 已验证**：
- **backend trait 层**（`MarsBackend`）：warp=64、MMA atom 目录（`HPCC_16x16x16_F32F16F16F32` /
  `_F32BF16BF16F32`）、copy atom、`pipeline=smem_multistage_sync`；对 TMA / wgmma / mbarrier /
  cluster / cp_async / fp8 等 Mars 硬件不具备或不支持的特性做**编译期诚实拒绝**（抛
  `BackendFeatureError`，绝不静默错误编译）。
- **C++ codegen**：生成针对 SDK `cute`+`hctlass` 的 kernel 源码（与已验证的 442 个 FA2-Mars
  kernel 同一套惯用法），经 `htcc -x hpcc` 编译为 `.so`，ctypes + torch stream 启动。
- **参考 kernel（真卡验证）**：tiled NT-GEMM **6/6 正确**（vs fp32 torch，rel ~3e-4）；
  attention forward（D=64，causal + non-causal，S=64–256 含多块）**全矩阵 8/8 通过**。
- 完整设计文档：CuTeDSL 管线分析、ROCm 后端模式、op 映射表（25 行）、能力损失核算、路线图。

**能力边界（诚实声明）**：
- 性能上限为 **FA2 级**（Mars 无 wgmma 异步流水 / TMA / mbarrier / warp-specialization / cluster）；
  FA3/FA4 级特性在 Mars 硬件上**不可实现**（设计文档 §1、§5 有逐项核算）。
- D=128 / bf16 / varlen 档位、FA4 API 面等为路线图后续项（DESIGN.md §8）。

## 编译

原型 kernel 由 `htcc` 编译（Mars HTHPCC SDK）。DSL 包本身为纯 Python（codegen 生成 C++，
再交 `htcc`）：

```bash
# 生成 kernel 源码（DSL → C++），然后：
htcc -x hpcc -O2 -std=c++17 --compiler-options -fPIC -w \
    -I<SDK cute/hctlass include> src.cpp -o lib.so -shared
```

端到端 demo（codegen → htcc → GPU → torch 对拍）见 `prototype/demo_dsl.py`。

## 验证

真卡（Mars GPU）验证结果：

| kernel | 结果 | 对照 |
|---|---|---|
| tiled NT-GEMM（M64N64K64 … M256N256K256，4-warp/8-warp） | **6/6 PASS** | vs fp32 torch，max\|diff\| ≤1.6e-2，rel ~3e-4（fp16 舍入） |
| attention fwd D=64（causal + non-causal，S=64–256 含多块） | **全矩阵 8/8 PASS**（≤1e-3） | vs fp32 参考 |

验证脚本：`prototype/mars_kernel_tests/{test_gemm_v1.py, test_attn_v1.py}`。

## 运行

```bash
# 本地（Mars 机器上）：DSL → codegen → htcc → 启动 → torch 对拍
$FA_VENV/bin/python prototype/demo_dsl.py

# 或控制通道模式（开发机经 ssh 驱动 Mars 机器）：
#   RemoteMarsRuntime(host=..., ...)  # host 由调用方或 MARS_HOST 提供
```

## Release 情况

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
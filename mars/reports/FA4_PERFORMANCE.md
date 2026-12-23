# FA4-on-Mars 性能实测

> `flash_attn_4_mars` 前向 TFLOPS 真机实测。测量脚本
> `mars/tests/bench_fa4_mars.py`（中位数口径：warmup 3 + 10 次重复取中位；
> 共享机器 run-to-run 波动，单次运行仅供量级判断）。
> FLOPs 口径：非 causal `4·B·H·S²·D`，causal `2·B·H·S²·D`（两 kernel 均跳过
> 全掩码 KV 块，causal 时间反映实际工作量）。

## 0. 参考点（同机历史实测，见仓库 docs / 相关技能）

| 参考 | 条件 | 数值 |
|---|---|---|
| MMA 循环峰值 | bf16/fp16 指令峰值（mma_perf 参考） | 239 TFLOPS |
| hcBLAS | 4096³ bf16 | 192–195 TFLOPS |
| HCFLASH（厂商库，**非本包路径**） | d=128 | ~145 TFLOPS |
| FA2-Mars（flash-attention-mars，**非本包路径**） | d=128 | ~102 TFLOPS |
| mars_hctlass_dsl v1 attention（本仓库原型，标量装载 + 单级 + P smem 往返） | D=64 | 3.5–3.6 TFLOPS |
| FA3-Mars（路由 FA2 的 API 层，**非 kernel 实现**） | — | 同 FA2 |

本包（fa4）为**独立 kernel 实现**（hctlass/cute + htcc），不路由 FA2/厂商库。

## 1. fa4 实测（真机 2026-12-23）

测量环境：Mars GPU（ht-smi 确认空闲卡）、SDK 3.10.2.6 工具链、
Mars 版 torch 2.13。tile 配置：BM=64/BN=64/4 warps，
stages 自动（D=64 → 2-stage；D=128 → 1-stage）。

| shape | fp16 fa4 | fp16 FA2-Mars | fa4/FA2 | 备注 |
|---|---|---|---|---|
| B1 H8 S1024 D64 非causal | **5.23** | 29.92 | 0.17 | |
| B1 H8 S2048 D64 非causal | **7.79** | 56.32 | 0.14 | 本包最佳 |
| B1 H8 S1024 D64 causal | **3.22** | 17.19 | 0.19 | 块跳过生效 |
| B1 H8 S2048 D64 causal | **5.52** | 42.02 | 0.13 | |
| B1 H8 S1024 D128 非causal | **5.04** | 42.48 | 0.12 | |
| B1 H8 S2048 D128 非causal | **7.08** | 62.14 | 0.11 | |
| B1 H8 S1024 D128 causal | **3.20** | 26.37 | 0.12 | |
| B1 H8 S2048 D128 causal | **5.15** | 59.11 | 0.09 | |

> 口径说明：`bench_fa4_mars.py --quick` 单次运行（warmup 3 + 10 次中位），共享机器；
> FA2 列为同次运行中 `flash_attn` 的实测值。fa4/FA2 ≈ 0.09–0.19 —— **fa4 当前为
> 正确性优先 + 基础优化（P→A 寄存器重解释、Q 常驻寄存器、128-bit 装载、2-stage 环）
> 的 v1 变体，吞吐仍远低于 FA2 成熟 kernel（差距来自 V 转置 smem 标量写、无异步
> copy/warp specialization、单级/两级流水深度不足）。诚实记录，不夸大。

## 2. 正确性（vs fp32 参考，`test_fa4_mars.py`）

**47/47 PASS**（Mars GPU，2026-12-23）。覆盖：fp16/bf16 × D64/D128 × causal/非 causal ×
尾块（S=100/192）× LSE（maxdiff ~1e-6）× sliding window（含 (0,0)/(−1,0)）× softcap
（15/30/50）× GQA × 交叉注意力（Sq≠Sk）× qkvpacked × varlen（含 LSE/GQA/softcap）×
combine（3 splits）× 7 项门禁拒绝 + deterministic（接受）。
`max|diff O|`：fp16 ≤1e-3；bf16 ≤6e-3；LSE ≤1e-6。

## 3. 性能结构分析（kernel 设计 ↔ 开销项）

相对 v1 基线（3.5 TFLOPS）的改进项（均已实现）：
1. **P→A 寄存器重解释**：消除每 KV 块的 P smem 写 + 读往返（v1 的主要开销）。
2. **Q fragment 寄存器常驻**：Q 的 smem→reg 拷贝移出 KV 循环。
3. **向量化 KV 装载**（128-bit ldg，行守卫）：v1 为标量 guarded 装载
   （8× 装载指令数）。
4. **2-stage KV 环 + 寄存器预取**（D≤64）：gmem 延迟与上一块计算重叠；
   `__syncthreads` 每块 1 次（v1 为 4 次/块）。
5. **causal 块跳过**：causal 计算量减半。

剩余开销（诚实记录，均为 roadmap 优化目标）：
- **V 转置 smem 存储的 bank conflict**：`__builtin_htc_byte_perm` 在本工具链
  不可靠（探针实证输出垃圾值），V 转置用标量 16-bit smem 存储；swizzle 布局
  或 LDS_TRANS atom 为后续优化。
- **无 warp specialization / 无异步 copy**：硬件限制（FA2 级天花板，
  DESIGN.md §5.3）；FA2-Mars 同栈 ~102 TFLOPS (d=128) 是现实上限参照。
- **D=128 为 1-stage**（smem 预算）：gmem 延迟部分暴露；BN=32/2-stage 变体
  待基准对比。
- 标量尾块守卫分支（S 非 tile 整数倍时）。
# fa4 — FlashAttention-4 API on Mars GPU

`flash_attn_4_mars` 是 **FlashAttention-4 公共 API 在 Mars GPU 上的独立实现**：
真实 kernel 经本仓库 `mars_hctlass_dsl` codegen 路径（CuTeDSL 风格 DSL → C++ →
`htcc` → Mars GPU）编译运行，使用 SDK `hctlass`/`cute`（htcore 16×16×16 MMA）。
**不路由到 flash_attn/FA2，不调用任何厂商注意力库。**

设计背景与硬件核算见仓库 [DESIGN.md](../DESIGN.md)；API 覆盖清单见
[mars/reports/FA4_API_COVERAGE.md](../mars/reports/FA4_API_COVERAGE.md)；
性能实测见 [mars/reports/FA4_PERFORMANCE.md](../mars/reports/FA4_PERFORMANCE.md)。

## 1. API（FA4 兼容子集）

```python
from flash_attn_4_mars import (flash_attn_func, flash_attn_varlen_func,
                               flash_attn_qkvpacked_func, flash_attn_combine,
                               get_scheduler_metadata)

# 稠密前向：q/k/v [B, S, H, D] fp16/bf16（末维连续）
out = flash_attn_func(q, k, v, softmax_scale=None, causal=False,
                      window_size=(None, None), softcap=0.0, return_lse=False)
out, lse = flash_attn_func(q, k, v, return_lse=True)   # lse: fp32 [B, H, S]

# 变长前向：q [total_q, H, D] + cu_seqlens（int32 [B+1]，设备张量）
out = flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
                             max_seqlen_q=S, max_seqlen_k=S, causal=True)

# 打包 QKV：qkv [B, S, 3, H, D]（strided view 解包，零拷贝）
out = flash_attn_qkvpacked_func(qkv, causal=False)

# split-KV 合并（纯 torch，上游语义；本包 kernel 本身不分 split）
out, lse = flash_attn_combine(out_partial, lse_partial)
```

**支持**（真机验证状态见 §3）：dense/varlen 前向；fp16/bf16；head_dim 为 16 的
倍数（验证 64/128）；causal（含 KV 块跳过）；滑窗（FA4 window 语义：query i
看 key `[i + sk - sq - left, i + sk - sq + right]`，None/-1 = 无界，(-1,0)=causal）；
softcap（FA4 语义：`softcap·tanh(scale·qk/softcap)`）；GQA（Hq % Hkv == 0）；
LSE（自然对数 logsumexp，全掩码行 = -inf）；交叉注意力（Sq ≠ Sk）；
任意 S（行守卫 + 尾块掩码）。

**不支持**（抛 `NotImplementedError` 并附原因，绝不静默丢弃）：qv/MLA、
learnable_sink、score_mod/mask_mod、aux/block-sparsity、pack_gqa（原生 GQA
无需打包）、num_splits>1（split-KV）、fp8、backward（前向包）。
`get_scheduler_metadata` 为文档化 stub（无 split 调度元数据可产）。
`deterministic` 接受为前向 no-op（仅影响 backward）。

## 2. Kernel 实现要点（FA2 级执行模型）

Mars 硬件无 wgmma/TMA/mbarrier/cluster/cp.async（DESIGN.md §4），故执行模型
为 FA2 级软件流水，但吸收了 FA2-Mars 生产 kernel 的已验证惯用法：

- **P→A 寄存器重解释**：QK 的 C-fragment 直接作为 PV 的 A-fragment（真机探针
  验证；FA2-Mars `gemm_rs` 惯用法）——**P 无 smem 往返**（v1 基线的主要开销之一）。
- **Q fragment 寄存器常驻**：Q 仅装载一次，fragment 跨整个 KV 循环复用
  （FA2-Mars `Is_Q_in_regs`）。
- **向量化 KV 装载**：`__builtin_htc_ldg_b128`（128-bit，行守卫）；V 经寄存器
  转置存入 smem `[D, N]`（`__builtin_htc_byte_perm` 在本工具链不可靠——探针
  实证输出垃圾值——故用标量 smem 存储，bank conflict 为已记录的优化目标）。
- **2-stage smem KV 环 + 寄存器预取**（D≤64 默认；D=128 smem 预算内自动降为
  1-stage）：预取块提前一个 KV 块发射 gmem 装载，`__syncthreads` 每块一次。
- **causal 块跳过**：全掩码 KV 块不计算（FA2 式）。
- 64-lane quad 行统计归约（xor 48/32/16，parallel raw-partner 形式）。

## 3. 验证状态（真机，2026-12-23）

- 正确性门禁 `mars/tests/test_fa4_mars.py`：**47/47 PASS**（fp16 阈 5e-3、bf16 相对阈
  2e-2、LSE 阈 1e-3）：fp16/bf16 × D64/D128 × causal/非 causal × 尾块 × LSE ×
  window × softcap × GQA × 交叉注意力 × qkvpacked × varlen（含 LSE/GQA/softcap）×
  combine × 门禁拒绝。
- 性能基准 `mars/tests/bench_fa4_mars.py`：最佳 **7.79 TFLOPS**（B1 H8 S2048 D64
  dense fp16；同次 FA2 56.3）。数据见
  [mars/reports/FA4_PERFORMANCE.md](../mars/reports/FA4_PERFORMANCE.md)。
- **诚实定位**：当前是正确性优先 + 基础优化的 v1 变体（P→A 寄存器重解释、Q 常驻
  寄存器、128-bit 装载、D≤64 两级环），吞吐仍显著低于 FA2 成熟 kernel（差距来自
  V 转置 smem 标量写、无异步 copy/warp specialization、流水深度不足）；
  FA2 级上限（~100 TFLOPS）是后续 P2 优化目标，非当前实测。

## 4. 运行

```bash
# Mars 机器上（GPU 空闲，先 ht-smi 确认）：
export CUDA_VISIBLE_DEVICES=<free>
python mars/tests/test_fa4_mars.py --smoke   # bring-up 子集
python mars/tests/test_fa4_mars.py           # 全矩阵
python mars/tests/bench_fa4_mars.py          # TFLOPS + FA2 对照

# 编译缓存（避免重复 htcc 编译）：
export FA4_MARS_CACHE=~/fa4-mars/cache
# tile 覆盖（基准测试用）：FA4_TILE_M / FA4_TILE_N / FA4_NUM_WARPS / FA4_STAGES
```

依赖：Mars HTHPCC 环境（htcc + SDK cute/hctlass 头）、Mars torch（`torch.cuda`
映射）、本仓库 `prototype/mars_hctlass_dsl`（经 `_bridge.py` 自动定位）。
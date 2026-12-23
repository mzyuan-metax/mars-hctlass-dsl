# API 覆盖文档 — mars-hctlass-dsl

> 本文档枚举 `mars_hctlass_dsl` DSL 包的**支持 API**（含签名级说明、参数约束、
> 到 hctlass/cute C++ 的映射）与**不支持的 API/特性**（含硬件/工程原因与门禁行为）。
> 架构背景见 [DESIGN.md](../../DESIGN.md)；性能实测见 [PERFORMANCE.md](PERFORMANCE.md)。
> 门禁行为由 `prototype/mars_kernel_tests/test_gates.py` 验证（105/105，本地 + 真卡）。

## 0. 覆盖速览

| 维度 | 数量 | 说明 |
|---|---|---|
| **公开 API（支持）** | **24** | 顶层 `__all__` 全量；每个都有约束与映射（§2） |
| 硬件级不支持（诚实拒绝） | 7 | TMA/wgmma/mbarrier/cluster/cp_async/PDL/FP8（§3.1） |
| 算法级不支持（roadmap 拒绝） | 9 | varlen/paged_kv/dropout/softcap/pack_gqa/split_kv/local/LSE/backward（§3.2） |
| 配置空间硬约束 | 6 类 | dtype/tile/head_dim/线程/smem/GEMM 几何（§3.3） |
| FA4 CuTeDSL API 刻意不暴露 | 10 | 无硬件对应或不在 codegen 路径（§3.4） |

**门禁原则**：绝不静默错误编译。硬件不具备 → `BackendFeatureError`；算法可表达但
codegen 未实现 → 带 `[roadmap: ...]` 原因的 `BackendFeatureError`；`can_implement_attention`
返回 `(bool, reason)` 而非抛异常（FA4 风格）。

## 1. 门禁机制（两层模型）

```
硬件能力层   Backend.capabilities()      tma/wgmma/mbarrier/cluster/cp_async/pdl/fp8
             （ISA 差异的文档化；Mars 全 False，Nvidia ref stub 按 sm80/sm90 取值）
      ↓
codegen 接受层  Backend.codegen_features  MarsBackend = ("dense", "causal")
             can_implement(f) = f in codegen_features   ← 接受门禁只看这层
             require(f)       → 不满足抛 BackendFeatureError（roadmap 特性附原因）
      ↓
kernel 规格层   KernelSpec.validate()      dtype/smem/线程/requested_features
             can_implement_attention(...)  FA4 风格 (bool, reason) 全量检查
             GemmNT/AttentionForward.__post_init__  构造期即门禁（fail-fast）
```

- **硬件能力 ≠ DSL 支持**：例如 Nvidia 参考 stub 的 `capabilities()["tma"]=True`（sm90
  硬件有 TMA），但 `can_implement("tma")=False`（该 stub 不带 codegen）。Mars 后端两层
  全 False（硬件没有），causal/dense 仅 codegen 层 True。
- **roadmap 特性**（`MarsBackend.ALGORITHMIC_FEATURES` 减去 `codegen_features`）：
  `local/varlen/paged_kv/dropout/softcap/pack_gqa/split_kv`。算法上 htcore 可表达
  （FA2-Mars 有对应惯用法），但当前 codegen 不生成 → 拒绝并附 roadmap 原因，
  **不假装支持**。

## 2. 支持的 API（24 个公开名）

### 2.1 `backend.py` — backend trait 层（8 个）

| API | 签名 / 作用 | 约束 | 映射到 C++ |
|---|---|---|---|
| `BackendFeatureError` | 门禁异常基类（`RuntimeError`） | — | —（Python 侧） |
| `MmaAtomSpec` | frozen dataclass：单条 ISA 级 MMA 指令目录项（`name/shape/elem_*/warp_size/frag_*_vals/row_reduce_shuffles/c_row_expr/c_col_expr`；`is_64_lane` 属性） | 目录项须与 SDK cute atom traits 一致 | SDK cute `MMA_Atom<...>` 的类型名字符串 |
| `Backend` | 抽象 trait：硬件事实（`warp_size/max_smem_bytes/max_threads_per_block/sm_count`）、能力旗标、`require()/is_roadmap()/capabilities()/can_implement()/mma_atom()/gmem_copy_atom()/smem_copy_atom()/check_dtype()` | 子类填表 | — |
| `MarsBackend` | Mars HTHPCC 后端：`arch ∈ {htcore1000, htcore1500}`（其余 `ValueError`）；warp=64、smem=64KB、threads≤1024、sm_count=104；`codegen_features=("dense","causal")`；dtype 目录 fp16/bf16/fp32（fp32 仅存储/累加，无输入 atom）；MMA atom 目录 `HPCC_16x16x16_F32F16F16F32` / `_F32BF16BF16F32`（16×16×16，64-lane，frag 4/4/4，行归约 xor 48/32/16）；copy atom `UniversalCopy<uint128_t>`(gmem)/`<uint64_t>`(smem) | arch 白名单；SDK 另有 K=32 atom（`HPCC_16x16x32_*`）未接 codegen（roadmap） | `TiledMMA<MMA_Atom<HPCC_16x16x16_*>, Layout<Shape<Int<nw>,1,1>>>`；`Copy_Atom<UniversalCopy<...>>` |
| `NvidiaCuteBackend` | 参考 stub（**不用于 Mars 编译**）：记录 ISA 差异（sm80: mma.sync 16x8x16 + cp.async + named barrier；sm90: +wgmma/TMA/mbarrier/cluster/PDL/fp8）；`codegen_features=()`（无 codegen） | 仅作特性对照文档 | — |
| `get_backend(name, arch)` | `"mars"` / `"nvidia-cute"` 注册表；未知名 `ValueError` | — | — |
| `Backend.mars(arch)` | 静态构造便捷入口（CuTeDSL 风格） | arch 同 MarsBackend | — |
| `Backend.nvidia_cute(arch)` | 同上（参考 stub） | — | — |

### 2.2 `dsl.py` — CuTeDSL 风格描述面（6 个）

| API | 签名 / 作用 | 约束 | 映射 |
|---|---|---|---|
| `DType` | 常量类：`Float16/BFloat16/Float32` | — | C++ 元素类型串 |
| `Tensor` | 宿主侧张量描述符（`shape/strides/dtype/ptr/name`；`ndim`、`is_contiguous_last()`） | cute.Tensor 类比；ptr 可为 None（launch 时由 torch 填充） | SDK cute `Tensor`（C++ 侧构造） |
| `TiledMMASpec` | `make_tiled_mma` 类比：`atom: MmaAtomSpec` + `warp_layout=(wm,wn,wk)`；`tile_mnk` 属性；`cxx()` 生成 C++ 类型串 | atom 须来自 backend 目录 | `TiledMMA<atom, Layout<Shape<Int<wm>,...>>, Layout<Shape<_1,_1,_1>>>` |
| `TiledCopySpec` | `make_tiled_copy` 类比：`atom_cxx/threads_per_row/elems_per_thread` | gmem↔smem staging 用 | `make_tiled_copy(Copy_Atom<...>, thr_layout, val_layout)` |
| `KernelSpec` | kernel 规格基类：`backend + config`；`validate()` 幂等执行 dtype/feature/smem/线程门禁 | 子类在 `__post_init__` 填 config 并调用 | — |
| `can_implement_attention(backend, dtype, head_dim, tile_m, tile_n, num_warps, is_causal=False, varlen=False, paged_kv=False, requested_features=())` | FA4 风格门禁，返回 `(bool, reason)`。检查顺序：dtype 在支持列 → dtype 有 fp32 累加 MMA atom → `head_dim%16==0` → `tile%16==0` → 线程数 ≤ 上限 → **`tile_m == 16*num_warps`**（TiledMMA M-band 布局）→ smem 估算 ≤ 上限 → causal/varlen/paged_kv/requested_features 逐项过 `can_implement` | 见 §5 门禁表 | — |

### 2.3 `codegen.py` — C++ 生成器（2 个）

| API | 签名 / 作用 | 约束 | 生成的 C++（已真卡验证的惯用法） |
|---|---|---|---|
| `emit_gemm_nt_cu(backend, dtype="float16", tile_m=64, tile_n=64, tile_k=32, num_warps=4, prefix="mhd_")` | 生成自包含 NT-GEMM `.cu`（`C[M,N] = A[M,K]·B[N,K]^T`，fp32 累加） | 仅 `MarsBackend`（否则 `NotImplementedError`）；dtype ∈ {fp16, bf16}（否则 `BackendFeatureError`）；tile 几何由 `GemmNT` 规格层门禁（§3.3） | `GemmTraits`（static 成员几何）+ `TiledMMA<HPCC atom>` + gmem/smem `make_tiled_copy` + `cute::gemm` K-loop + 手写 HPCC C-fragment epilogue（row=`16*(nw*mm+w)+t%16`, col=`16*nn+4*(t/16)+v`）+ `extern "C"` launcher（`hcStream_t`、`hcGetLastError`） |
| `emit_attention_fwd_cu(backend, dtype="float16", tile_m=64, tile_n=64, head_dim=64, num_warps=4, is_causal=False, prefix="mhd_")` | 生成自包含 attention-forward `.cu`（`O = softmax(QK^T·scale)·V`，online softmax，fp32 累加） | 同上；`head_dim%16==0`；`tile_m==16*num_warps` | `AttnFwdTraits` + Q/K/P/V^T smem 布局（V 存储期转置 `[D,N]`）+ 64-lane quad 行统计归约（`__shfl_xor_sync` 48/32/16，parallel raw-partner 形式）+ causal/边界 `-INFINITY` 掩码 + `__builtin_exp2f` online softmax + P→smem→A 往返 + `extern "C"` launcher |

### 2.4 `runtime.py` — 编译/启动桥（6 个）

| API | 签名 / 作用 | 约束 |
|---|---|---|
| `CompileError` | htcc 编译失败异常（含 CMD 与 stderr 尾部） | — |
| `MarsCompileConfig` | `hpcc_path="/opt/hpcc"`、`include_dirs`、`extra_flags`、`opt="-O2"`、`std="-std=c++17"`、`htcc_timeout_s=3`（`HTCC_TOOLCHAIN_PROGRAM_TIMEOUT` 防 arch-probe 挂起）；`htcc()`/`command()` | include 须同时提供 `cute/` 与 `hctlass/`（SDK `/opt/hpcc/include` 即满足） |
| `compile_local(src, out, cfg, env_extra)` | 子进程跑 htcc；失败抛 `CompileError` | 须在 Mars 机器（htcc 存在） |
| `load_launcher(so, fn_name)` | ctypes 加载 `extern "C"` launcher（`restype=c_int`） | .so 须已编译 |
| `LocalMarsRuntime` | 本机制编译+运行：`build(cu_src, tag)` 写 .cu→htcc→.so；`torch_stream()` 取 torch 当前流句柄 | torch 仅 Mars 可用 |
| `RemoteMarsRuntime` | ssh 控制通道模式：`host=`（或 `MARS_HOST` 环境变量，**无硬编码端点**）、`compile_remote()`、`run_python_remote()`；flaky-SSH 由调用方重试 | 开发机 → Mars 控制通道 |

### 2.5 `kernels/` — kernel 规格与句柄（5 个公开名 + 1 基类）

| API | 签名 / 作用 | 约束（构造期门禁，fail-fast） |
|---|---|---|
| `GemmNT` | `KernelSpec` 子类：`tile_m/tile_n/tile_k/num_warps/dtype`；`build(runtime, prefix)` → `GemmNTHandle` | dtype 须有 fp32 累加 atom（fp8/fp32 输入拒绝）；`tile_k%16==0`；**`tile_m==16*num_warps`**；**gmem copy 精确平铺不变量 `tile_m==tile_n==num_warps·warp_size·elems_per_load/tile_k`**（16-bit dtype → `tile_k=32`）；smem=`(tile_m+tile_n)·tile_k·sizeof` ≤ 64KB；线程 ≤ 1024。当前已验证配置：64×64×32/4w 与 128×128×32/8w（fp16+bf16） |
| `GemmNTHandle` | `CompiledKernel` 子类；`__call__(A, B, stream=None)`：A `[M,K]`、B `[N,K]`（行主、末维连续）→ 返回 C `[M,N]` 同 dtype；内部 `torch.cuda.synchronize()` + rc 检查 | M/N/K 须为对应 tile 整数倍（见下注；v1 无尾块谓词） |
| `AttentionForward` | `KernelSpec` 子类：`head_dim/tile_m/tile_n/num_warps/dtype/is_causal/requested_features`；`build()` → `AttentionForwardHandle` | 全量过 `can_implement_attention`（§2.2）；`requested_features` 中任何不可用特性 → `BackendFeatureError`。已验证：D=64、64×64/4w（fp16+bf16、causal+非 causal、S=64–256）；扩展（`test_dsl_configs.py`）：D=128、BN=128、BM=128/8w（fp16） |
| `AttentionForwardHandle` | `__call__(Q, K, V, stream=None)`：Q/K/V `[B,H,S,D]` 连续 → O 同形状；scale=`1/√D·log2(e)` 内置 | 同上 |
| `CompiledKernel` | 句柄基类：`lib/launcher/so_path/meta`；`__call__` 由子类实现张量编组 | — |

> 注（GEMM 尾块）：当前 codegen 的 GEMM kernel 按 `ceil` grid 启动，但 kernel 内
> A/B tile 拷贝与 C epilogue 存储均无越界谓词——**M/N 非 tile 整数倍时 C 越界写、
> K 非 tile 整数倍时 A/B 越界读**。使用约束：M、N、K 须为对应 tile 的整数倍
> （尾块谓词/残块处理在 roadmap）。`AttentionForward` 无此问题（guarded scalar
> 装载 + 输出谓词 + `gc>=S` 掩码，S 任意值，已验证 S=64–256 含非整除 192）。

## 3. 不支持的 API / 特性（含原因）

### 3.1 硬件 / ISA 级（Mars GPU 不具备 — 编译期诚实拒绝）

| 特性 | 为何不支持 | 门禁行为 |
|---|---|---|
| **TMA**（张量内存加速器 / bulk async copy） | htcore 无 TMA 硬件单元；SDK cute 无 `SM90_TMA_LOAD` 对应物 | `require("tma")` → `BackendFeatureError`；`can_implement_attention(requested_features=("tma",))` → `(False, "tma: not available ... hardware/SDK")` |
| **wgmma**（warpgroup 异步 MMA） | MMA 为 warp 同步 wmma（`__builtin_htc_mma_16x16x16*`）；无 wgmma 指令 | 同上（`"wgmma"`） |
| **mbarrier / 异步 producer-consumer 流水** | 无跨 warp 硬件 barrier；`PipelineTmaAsync/PipelineCpAsync` 无对应物 → 流水模型只有 `smem_multistage_sync`（`__syncthreads` + 寄存器预取），即 FA2 级 | `require("mbarrier")` 拒绝；`pipeline_kinds` 不含任何 async 类型 |
| **cluster / 分布式共享内存** | 无 cluster 启动、无 DSMEM | `require("cluster")` 拒绝 |
| **cp.async** | hctlass 明确不支持（"hctlass not support cp_async now"）；cute 的 `HPCC_CP_ASYNC_CACHEGLOBAL` 是**同步 stub**；FA2-Mars 置 `Has_cp_async=false` | `require("cp_async")` 拒绝；gmem 拷贝走同步 `UniversalCopy` |
| **PDL**（programmatic dependent launch / grid 依赖控制） | 无对应运行时硬件特性 | `require("pdl")` 拒绝 |
| **FP8 MMA**（e4m3/e5m2） | htcore1000/1500 无 fp8 MMA 内核（仅更新代际有 `HPCC_16x16x32_F8*`）；`has_fp8` 对一切可构造 arch 为 False | `require("fp8")` 拒绝；`can_implement_attention(dtype="float8_e4m3")` → dtype 不支持 |

### 3.2 算法级：codegen 未实现（roadmap 拒绝 — 附原因，不假装支持）

| 特性 | 状态 / 原因 | 门禁行为 |
|---|---|---|
| **varlen**（变长序列 / cu_seqlens） | 算法可表达（FA2-Mars `BlockInfo` 惯用法存在），当前 codegen 不生成 | `can_implement_attention(varlen=True)` → `(False, "varlen: algorithmically expressible ... not implemented in the current codegen (roadmap)")`；`require("varlen")` 附 `[roadmap: ...]` |
| **paged_kv**（分页 KV cache） | 同上（FA2-Mars/FlashMLA 有分页惯用法，DSL 未接） | 同上（`"paged_kv"`） |
| **dropout** | 未实现（前向推理原型；训练侧 dropout 需 RNG + LSE 保存） | 同上 |
| **softcap**（logit softcap） | 未实现 | 同上 |
| **pack_gqa**（GQA 打包） | 未实现 | 同上 |
| **split_kv**（split-KV decode + combine） | 未实现 | 同上 |
| **local / 滑窗** | 未实现（causal 掩码机制在，窗口掩码未接） | 同上 |
| **LSE 输出**（logsumexp，backward 需要） | 未实现（kernel 只回 O） | 无对应参数；API 面不存在 |
| **backward** | 未实现（本 DSL 当前仅 forward；FA4 backward 为独立 kernel 族） | 无对应 kernel 规格 |

### 3.3 配置空间硬约束（可表达但当前 codegen 的几何限制）

| 约束 | 原因 | 违反时 |
|---|---|---|
| 输入 dtype 仅 **fp16/bf16**（fp32 仅累加/存储） | MMA atom 目录只有 fp16/bf16 输入（fp32 无 atom；fp8 见 §3.1） | `Backend.mma_atom` / `can_implement_attention` → `BackendFeatureError` / `(False, ...)` |
| `head_dim % 16 == 0`；`tile % 16 == 0` | 16×16×16 MMA atom 的 K/M/N 粒度 | `can_implement_attention` → `(False, "head_dim ... multiple of 16 ...")` |
| attention **`tile_m == 16·num_warps`** | TiledMMA M-band 布局：每 warp 拥有一条 16 行 M-band（mask/epilogue 按 `row=16*w+t%16` 编码，mm 模式恒 1） | `(False, "tile_m must equal 16*num_warps ...")` |
| GEMM **`tile_m == tile_n == 16·num_warps`** 且 **`tile_k == 32`**（16-bit） | gmem tiled-copy 精确平铺不变量：线程布局 `(nw·64/(tk/8), tk/8)` 须恰好覆盖 A、B tile；矩形 tile / 其他 K 步长需 per-operand copy（roadmap） | `GemmNT.__post_init__` → `BackendFeatureError("tile geometry not expressible ...")` |
| 线程 ≤ 1024/block；smem ≤ 64KB | htcore 硬件上限 | `KernelSpec.validate` / `can_implement_attention` → `BackendFeatureError` / `(False, "smem estimate ...")` |
| GEMM 的 M/N/K 须为 tile 整数倍（尾块无谓词） | v1 codegen 无越界谓词（§2.5 注） | 使用约束（违反 = 越界读，非门禁拦截） |

### 3.4 FA4 CuTeDSL API：刻意不暴露（无硬件对应 / 不在 codegen 路径）

| FA4 CuTeDSL API / 概念 | 不暴露原因 |
|---|---|
| `cute.compile`（Python → MLIR → PTX → cubin JIT 路径） | 本 DSL 走 **codegen C++ → `htcc -x hpcc`**（DESIGN.md §5.1 决策 1）：SDK cute 是 C++ 头文件库，无 MLIR/PTX 后端；MLIR 原生路径为 P4 stretch（triton-mars/llvm-mars GPUToHPCC 方言） |
| `SM90_MMA_F16BF16_SS`（wgmma atom） | 硬件无 wgmma（§3.1） |
| `SM90_TMA_LOAD` / tensormap 描述符 | 硬件无 TMA（§3.1） |
| `PipelineTmaAsync` / `PipelineCpAsync` / mbarrier 原语 | 无硬件 barrier（§3.1）；流水模型为 `smem_multistage_sync` |
| `NamedBarrier` / warp-role 分裂（load/MMA/softmax/correction 角色） | 无跨 warp barrier 硬件；所有 warp 统一 load+compute（FA2 模型） |
| cluster 启动 / 分布式 smem API | 硬件无 cluster（§3.1） |
| `flash_attn_func` / `flash_attn_varlen_func` / `flash_attn_qkvpacked_func` 等 wrapper | P3 路线图：varlen/paged 未入 codegen（§3.2）；当前 API 面是 kernel 规格（`GemmNT`/`AttentionForward`），不是 drop-in 函数 wrapper |
| `flash_attn_with_kvcache`（paged decode） | 同上（paged_kv roadmap） |
| autotune / tile scheduler / persistent kernel | 未实现；当前为 `blockIdx` 直接 grid 映射（FA2-Mars 同款） |
| `SmemAllocator` / `cute.struct` 动态 smem | v1 用静态 `__shared__`（手动管理）；动态分配为 roadmap |

### 3.5 Op 映射速览（CuTeDSL 概念 → hctlass/Mars）

完整 19 项映射表见 [DESIGN.md §5.2](../../DESIGN.md)；能力损失核算见 §5.3。速览：

| 类别 | 条目 | Mars  fate |
|---|---|---|
| 1:1 同名可用 | `cute.Tensor/make_tensor/local_tile`、`cute.gemm`、`partition_fragment_A/B/C`、`make_tiled_copy(_A/_B)`、`retile_D` | SDK cute 直接提供 |
| 换 atom/形状 | `make_tiled_mma`（16x8x16→16x16x16，warp 32→64） | `TiledMMA<HPCC_16x16x16_*>` |
| 同步替代异步 | `cp.async` 族 → 同步 `UniversalCopy` + `__syncthreads`；TMA 族 → 无 | FA2 级流水 |
| 软件模拟 | mbarrier 流水 → N-stage smem ring + syncthreads；P→A 寄存器重排 → smem round-trip（v1）/ byte-perm（opt）；V 转置装载 → 存储期转置 | 正确性优先 |
| 门控拒绝 | wgmma/TMA/cluster/mbarrier/FP8 | `BackendFeatureError` |
| 编译器替换 | `cute.compile`→MLIR→PTX | codegen C++→`htcc` |

## 4. 特性矩阵（feature × backend）

| 特性 | MarsBackend (htcore1000/1500) | NvidiaCuteBackend sm80（参考） | NvidiaCuteBackend sm90（参考） |
|---|---|---|---|
| warp 大小 | 64 | 32 | 32 |
| MMA atom | 16×16×16 wmma（f16/bf16，fp32 acc） | 16×8×16 mma.sync | wgmma 16×8×16/64×... |
| fp16 / bf16 | ✅（atom 目录 + codegen） | ✅ | ✅ |
| fp32 输入 MMA | ❌（无 atom） | ❌（tf32 另说） | ❌ |
| fp8 | ❌（无内核，gated） | ❌ | ✅（硬件） |
| TMA | ❌ | ❌ | ✅（硬件；stub 无 codegen） |
| wgmma | ❌ | ❌ | ✅（硬件；stub 无 codegen） |
| mbarrier | ❌ | ✅（named barrier） | ✅ |
| cluster / DSMEM | ❌ | ❌ | ✅（硬件） |
| cp.async | ❌（同步 stub） | ✅ | ✅ |
| PDL | ❌ | ❌ | ✅（硬件） |
| 流水模型 | `smem_multistage_sync` / `register_prefetch` | `cp_async_multistage` | + `tma_warp_specialized` / `umma_warp_specialized` |
| smem / 线程上限 | 64KB / 1024 | 160KB / 1024 | 227KB / 1024 |
| **DSL codegen 特性** | `dense`、`causal` | —（stub） | —（stub） |
| roadmap（拒绝+原因） | `local/varlen/paged_kv/dropout/softcap/pack_gqa/split_kv` | — | — |

> stub 列读法：`capabilities()` 文档化**硬件**差异；stub 自身 `codegen_features=()`，
> 故其 `can_implement()` 全 False——「硬件有」≠「本 DSL 能生成」。

## 5. 能力门禁表（哪个调用、什么条件、抛什么）

| 调用点 | 触发条件 | 结果 |
|---|---|---|
| `Backend.require(f)` | `f ∉ codegen_features` | `BackendFeatureError: backend 'mars-hctlass' (...) does not support '<f>' (codegen-supported: ['causal','dense']; hardware caps: {...})`；roadmap 特性追加 `[roadmap: algorithmically expressible ..., not implemented in the current codegen]` |
| `Backend.can_implement(f)` | 同上 | `False`（不抛） |
| `Backend.mma_atom(dt, acc)` | `(dt, acc)` 不在 atom 目录 | `BackendFeatureError: no MMA atom for (<dt>, <acc>)` |
| `Backend.check_dtype(dt)` | `dt ∉ supported_dtypes` | `BackendFeatureError: dtype '<dt>' not supported` |
| `KernelSpec.validate()` | `smem_bytes`/`num_threads` 超 backend 上限 | `BackendFeatureError: smem usage ...B exceeds ...` / `threads ... exceeds ...` |
| `can_implement_attention(...)` | dtype 不在支持列 / 无 fp32-acc atom / `head_dim%16` / `tile%16` / 线程超限 / `tile_m≠16·nw` / smem 估算超限 / causal·varlen·paged_kv·requested_features 不可用 | `(False, <reason>)`，reason 区分 hardware / roadmap / 几何约束（§2.2 顺序） |
| `GemmNT.__post_init__` | 无 atom dtype / `tile_k%16` / `tile_m≠16·nw` / gmem-copy 平铺不变量破坏 | `BackendFeatureError`（构造期） |
| `AttentionForward.__post_init__` | `can_implement_attention` 任一失败（含 `requested_features`） | `BackendFeatureError: AttentionForward not implementable: <why>` |
| `emit_gemm_nt_cu` / `emit_attention_fwd_cu` | 非 MarsBackend | `NotImplementedError`（codegen 目前仅 Mars） |
| 同上 | dtype 无元素类型或无 fp32-acc atom（如 fp32/fp8 输入） | `BackendFeatureError`（不再是裸 `KeyError`） |
| `MarsBackend(arch)` | arch ∉ {htcore1000, htcore1500} | `ValueError` |
| `get_backend(name)` | 未注册名 | `ValueError` |
| `RemoteMarsRuntime(...)` | 无 host 且无 `MARS_HOST` | `ValueError`（无硬编码端点） |

## 6. 验证状态（门禁与端到端）

| 项 | 结果 | 方式 |
|---|---|---|
| 门禁套件 `test_gates.py` | **105/105 PASS**（本地 Python + Mars 各跑一遍） | §3 全部拒绝路径 + §2 接受路径 + 异常类型/消息断言 |
| 端到端 demo `demo_dsl.py`（Mars GPU） | **18/18 PASS**：门禁矩阵（7 硬件拒绝 + dense/causal 接受 + 6 roadmap 拒绝 + 10 条 can_implement 用例）+ fp16/bf16 GEMM（M128³，rel 判据）+ fp16/bf16 attention（D=64，S∈{64,128,192,256}，causal+非 causal，vs fp32 torch ≤2e-2） | codegen → htcc → GPU → torch 对拍全链路 |
| 扩展配置 `test_dsl_configs.py`（Mars GPU） | **12/12 PASS**：8-warp GEMM 128×128×32、attention D=128（≤1.0e-3）、BN=128（≤8.8e-4）、BM=128/8w（≤7.4e-4） | 同上 |
| 手写参考 kernel（前序验证） | GEMM 6/6、attention D=64 全矩阵 8/8（vs fp32 torch） | `mars_kernel_tests/{test_gemm_v1.py, test_attn_v1.py}` |

> 诚实声明：上表只列**已验证**项。未验证的路线图表项（varlen/paged_kv/D=128 之外的
> 档位、backward、LSE 等）一律按「不支持」处理，门禁会拒绝并给出原因。

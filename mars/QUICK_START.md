# QUICK_START — mars-hctlass-dsl

> 根目录 README「编译/验证/运行」三节只留可复制代码块；详细步骤与注意事项
> 统一在此。环境口径见 [ENV.md](ENV.md)；约束与踩坑见根目录 AGENTS.md §4。

## 1. 构建（纯 Python DSL + htcc 参考 kernel）

DSL 包（`prototype/mars_hctlass_dsl/`）为纯 Python，无编译步骤；参考 kernel 与
codegen 产物经 `htcc -x hpcc` 编译（demo/bench 流程自动完成）：

```bash
# codegen 产物手工编译口径（demo_dsl.py 自动做）：
htcc -x hpcc -O2 -std=c++17 --compiler-options -fPIC -w \
    -I/opt/hpcc/include/cute -I/opt/hpcc/include/hctlass \
    src.cpp -o lib.so -shared
```

fa4 子包（`fa4/flash_attn_4_mars/`）同为纯 Python + 运行时 htcc 编译；wheel：
`python -m pip wheel fa4 --no-index --no-deps --no-build-isolation -w dist/`。

## 2. 验证（功能测试闭环）

一键 runner（GPU1 + flock + PYTHONPATH=prototype + 结构自检 + 测毕 ht-smi 复核）：

```bash
bash mars/tests/run_all.sh                # gates + GPU 套件（GEMM/attention/configs）
DSL_SKIP_GPU=1 bash mars/tests/run_all.sh # 仅门禁（无 GPU 机器）
```

- 退出码 0 = ALL PASS；报告落盘 /tmp/dsl-functional-*.log。
- 单套件直跑：`python3 mars/tests/test_gates.py`（105/105，无需 GPU）、
  `test_dsl_configs.py`（12/12）、`test_gemm_v1.py`（6/6）、`test_attn_v1.py`（8/8）。
- 注意：`mars/tests/` 副本的 `..` 相对层级不含 prototype 包路径——runner 已
  export `PYTHONPATH=$REPO/prototype`；直跑单套件时须自行带上。

## 3. 运行（Demo 与性能）

```bash
python3 prototype/demo_dsl.py          # 端到端 18/18（codegen→htcc→GPU→对拍）
python3 prototype/bench_dsl.py --bf16  # GEMM/attention TFLOPS + hcBLAS 对照
```

控制通道模式（开发机经 ssh 驱动）：`RemoteMarsRuntime(host=...)`（host 由调用方
或 MARS_HOST 提供，无硬编码端点）。

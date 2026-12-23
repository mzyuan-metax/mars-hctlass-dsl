# mars-hctlass-dsl 安装与运行提示词

> 结构化提示词：环境检测 → 下载源码 → 编译 → 安装 → 运行 Demo。
> 设计与维护约定见 [DESIGN.md](../../DESIGN.md) 与 [AGENTS.md](../../AGENTS.md)。

## 1. 环境检测

```bash
python3 --version                 # 需 ≥ 3.10（纯 Python DSL 包）
which htcc                        # HTHPCC SDK 编译器（kernel codegen 产物编译）
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
ls /opt/hpcc/include              # SDK cute / hctlass 头文件（codegen 依赖）
```

## 2. 下载源码

```bash
git clone https://github.com/mzyuan-metax/mars-hctlass-dsl.git
cd mars-hctlass-dsl
```

## 3. 编译

DSL 包本身为纯 Python（无需编译）；参考 kernel 与 codegen 产物由 `htcc` 编译
（demo 流程自动完成 codegen → htcc → 装载）：

```bash
# 无需手工编译；端到端 demo 会自动生成 C++ 并调 htcc 编译为 .so
```

## 4. 安装

```bash
bash mars/scripts/install_deps.sh        # 依赖（离线感知：优先本地 wheelhouse）
python3 -m pip install -e prototype/     # DSL 包（editable；或加入 PYTHONPATH）
```

## 5. 运行 Demo

```bash
python3 prototype/demo_dsl.py            # 端到端：门禁 → codegen → htcc → GPU → torch 对拍（18/18）
python3 mars/tests/test_gates.py         # 特性门禁套件（105/105，本地无需 GPU）
python3 prototype/bench_dsl.py --bf16    # 性能测量（GEMM/attention TFLOPS + hcBLAS 对照）
```

测试条件：`test_gates.py` 本地可跑；demo/bench 需 Mars GPU 真卡 + HTHPCC SDK。

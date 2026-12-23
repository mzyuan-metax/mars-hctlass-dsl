# mars-hctlass-dsl 依赖清单（纯 Python DSL + htcc 混合项目）

> 单一事实源：本文件 + `mars/scripts/install_deps.sh`。
> 真机验证基线：HTHPCC SDK 3.10.2.6，torch 2.13（Mars 构建）。

## 软件栈门槛

| 组件 | 版本 | 说明 |
|---|---|---|
| HTHPCC SDK | ≥ 3.10.2.6（验证基线 3.10.2.6） | `htcc` 编译器 + `cute`/`hctlass` C++ 头（codegen 生成代码的编译依赖） |
| Mars 版 PyTorch | 2.13（Mars 构建） | 对拍参考与 stream 装载；PyPI torch 不可直接替代 |
| Python | ≥ 3.10 | 纯 Python DSL 包（dataclass/type-hints 风格） |

## Python 依赖（pip）

| 包 | 版本 | 说明 |
|---|---|---|
| torch | 2.13（Mars 构建） | 见上 |

> DSL 包核心（backend/dsl/codegen/runtime）仅依赖标准库 + torch；
> 快速安装：`pip install torch`（Mars 构建），其余为 SDK 侧组件（htcc/cute/hctlass，随 SDK 安装）。

## 运行条件

- `test_gates.py`：纯逻辑门禁断言，本地（无 GPU）可运行。
- demo/bench/真卡测试：需 Mars GPU + SDK 运行时库（`LD_LIBRARY_PATH` 含 SDK lib）。

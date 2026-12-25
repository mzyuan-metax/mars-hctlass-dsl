# ENV — 真机环境快照 — mars-hctlass-dsl

> 真卡机环境事实口径（无 IP/凭据）。复现对照此文件；约束与过程见根目录
> AGENTS.md §3–§4。

| 项 | 值 |
|---|---|
| GPU | Mars GPU（本活动统一 GPU1；GPU0 可能有外部负载——曾被邻居任务占用，runner 前 ht-smi 核验） |
| SDK | HTHPCC SDK 3.10.2.6（`/opt/hpcc`：htcc + cute/hctlass 头 + 运行时库） |
| 编译器 | `htcc -x hpcc`（codegen 产物与参考 kernel 编译） |
| Python | ≥ 3.10（fa-venv torch 2.13.1 mars 构建可用） |
| 框架 | Mars 版 torch 2.13.1（对拍参考 + stream 装载） |
| 包路径 | `prototype/mars_hctlass_dsl/`（runner 自动 PYTHONPATH） |
| GPU 锁 | `flock -w 7200 ~/.gpu-test.lock`（runner 内置） |
| 资源纪律 | 测毕 ht-smi 复核 Process 段无遗留；不抢卡、不 pkill -f |

## 关键环境变量

```bash
export HPCC_PATH=/opt/hpcc
export PATH=$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib
export PYTHONPATH=<repo>/prototype
```

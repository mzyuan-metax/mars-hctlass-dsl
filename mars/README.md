# mars/ 目录说明 — mars-hctlass-dsl

移植新增文件总目录（原型树结构不动，只增不改）。维护本目录所依赖的技能：
`mars-hpcc-github`（目录/测试/发布规范）、`mars-hpcc-gpu-specs`（MMA/warp 规格）、
`mars-hpcc-dev-cpp`（htcc/hctlass/cute 口径）。（技能仅名字，不随仓推送。）

| 路径 | 用途 |
|---|---|
| `README.md` | 本文件（目录总说明） |
| `QUICK_START.md` | 详细构建/验证/运行步骤（根 README 三节只留代码块） |
| `ENV.md` | 真机环境快照（无 IP/凭据） |
| `DEPS.md` | 依赖单一事实源 |
| `PROMPT.md` | 完整提示词 |
| `docs/` | （设计文档在根 DESIGN.md；此处留索引位） |
| `reports/` | 五类覆盖清单（api-coverage / ops-coverage）+ API_COVERAGE / PERFORMANCE / FA4_* 专项 + charts/ |
| `tests/` | 可复现测试副本（源：prototype/mars_kernel_tests/；runner：`run_all.sh`） |
| `scripts/` | `install_deps.sh`（离线感知依赖安装） |

与仓库根目录的分工：根 `README.md` / `README_CN.md` = 对外门面（十节）；
根 `AGENTS.md` = 约束/踩坑/验证数据全载体（§3 验证状态 + §4 bring-up 实证）；
`prototype/` = 设计原型源码（DSL 包 + 参考 kernel + demo/bench）；
`fa4/` = FA4 API 子包（flash_attn_4_mars）。

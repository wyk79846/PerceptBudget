# PerceptBudget · Orin NX 的 M4 行为基准

本分支保存发布版 `m4-r4-nx-window20-no-ordinary-point`。它是 RelayRT 接口重构的行为对照。π0.5 在 NX 上以 Full、Fast 和 Continue 三种模式运行，用动作前瞻安排刷新和调频，抓持报警触发高频 Full 恢复。

## 评测记录

2026 年 11 月 18 日启动的 LIBERO 闭环评测固定 seed 8，覆盖四个任务集各 10 个任务、每任务 50 个官方初态。M4 成功 **1,846 / 2,000（92.30%）**。Spatial 成功 459/500，Object 486/500，Goal 475/500，Long 426/500。

[原始评测计划](docs/metrics/nx_seed8/plan.json) · [原始结算](docs/metrics/nx_seed8/progress.json) · [配置预检](docs/metrics/nx_seed8/configuration-preflight.json)

## 源码与配置

`perceptbudget/`、`scripts/`、`tests/`、`patches/` 和 `third_party/` 对应评测发布目录中的源文件。根目录的 [m4_final.json](m4_final.json) 与原始评测计划内的 `release_profile` 相同。[assets](assets/) 中保存了当时的基础配置、动作阈值、设备成本和 CNN 报警恢复预算。配置保留评测机原路径，便于逐项核验。

复核单次运行的参数可使用以下命令：

```bash
python scripts/run_m4_final.py --seed 8 --init 0 --dry-run
```

全量评测入口为 [scripts/run_m5.py](scripts/run_m5.py)。在配置好依赖的 NX 上，用以下命令生成与原实验相同范围的新计划：

```bash
python scripts/run_m5.py --seed 8 --methods m4_final --prepare
```

## 外置依赖

原实验使用自训的 302,018 参数腕部 CNN `grip_model_medium302k.pt`，该权重与 π0.5 checkpoint 由项目评测环境提供。CNN 放在 `release_directory` 对应的资产目录中，可以按 [SHA-256 清单](assets/SHA256SUMS) 核验。完整闭环还使用 FlashRT、OpenPI、LIBERO 以及与原始 40 任务对应的已编译环境缓存。

换机器时，先在本地配置副本中把 `m4_final.json` 的 `release_directory` 指向本次检出的 `assets/`，把 `environment_model_cache_source` 指向匹配的缓存。核对 `config.json`、`assets/base_config.json` 与运行入口中的解释器、模型、输出和后端路径。重构对照使用相同设备预算和模型配置。

[日常开发分支](https://github.com/wyk79846/PerceptBudget/tree/project/perceptbudget)

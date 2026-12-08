# OpenLoong Competition（青龙 / 玲珑开源人形机器人竞赛）

本仓库包含 OpenLoong 人形机器人竞赛赛题说明、官方仿真程序、竞赛版 `openloong_sdk` 及基线参考代码。

## 赛题目录

| 赛项 | 路径 | 平台与控制框架 | 说明 |
| --- | --- | --- | --- |
| **Master-1 · 赛题一**：工厂警示取货与方向引导动作复刻 | [`Master-1/Problem-1/`](Master-1/Problem-1/README.md) | 玲珑 2.0（LingLong 2.0）+ `plan_teleop_wbc`（Plan 301） | 基于单目 RGB 视频实时人体姿态估计与动作重映射，复刻停止警示、取货引导与转运方向引导动作 |

## 快速开始（赛题一）

1. **阅读赛题规则与评分细则**：[`Master-1/Problem-1/README.md`](Master-1/Problem-1/README.md)
2. **安装竞赛版 SDK**（仅依赖 Python 3.10+ 与 `numpy`）：
   ```bash
   cd Master-1/Problem-1/Final/openloong_sdk
   ./install.sh --python "$(which python3)" --editable
   ```
3. **启动官方仿真程序**（Linux `x86_64`）：
   ```bash
   ./Master-1/Problem-1/Final/sim_gui/loong_final_sim_x64.bin
   ```
4. **运行重映射基线模板与示例**：参见 [`Master-1/Problem-1/Final/retarget_baseline/README.md`](Master-1/Problem-1/Final/retarget_baseline/README.md) 与 [`Master-1/Problem-1/Final/openloong_sdk/examples/README.md`](Master-1/Problem-1/Final/openloong_sdk/examples/README.md)。

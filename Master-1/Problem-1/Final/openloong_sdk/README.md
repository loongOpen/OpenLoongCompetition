# OpenLoong SDK

OpenLoong SDK 在上位机上计算关节轨迹，通过网线连接灵龙 2.0 的原运控。UDP 8006 返回 31 个逻辑关节和 IMU 反馈，UDP 7667 将双臂目标交给原生 Plan 301 的 82 子模式。腿和腰由原运控控制。URDF 运动学接口提供离线 FK、雅可比和带限位 IK。

## 版本与范围

当前 `0.13.0` 是主机侧最小 SDK，包含 8006 反馈、7667 双臂目标、URDF 运动学和 TXT 轨迹回放。它**不包含** RGB 视频姿态估计/重映射、头部或逐指控制、自动 ready/reset/stop、碰撞与稳定性检查；赛题的 RGB→机器人动作链路需由上层应用实现。

`robot/linglong_l_v2` 是 26 关节精简运动学模型，不含头/腰关节和 mesh 文件；整机模型与标定需另行提供。臂关节位置限位以 `robot.urdf` 为准；`layout.json` 保留逻辑槽位、分组、URDF 镜像限位和臂速度/发送频率。0.10 的 `bridge`、`RobotClient`、`openloong.rl`、`openloong.service`、`tele_wbc` API 已移除，迁移说明和已知限制见 [CHANGELOG](CHANGELOG.md)。

## 安装

需要 Python 3.10 或更新版本。Python 包名为 `openloong`，安装依赖 NumPy。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python examples/play_arms.py /path/to/arms.txt
```

将 `/path/to/arms.txt` 替换为自己的轨迹路径。这条示例命令离线读取轨迹并输出帧数、源时长和计划回放时长。

## 在比赛仿真中测试

从比赛目录启动随附的 [仿真程序](../sim_gui/loong_final_sim_x64.bin)。

```bash
../sim_gui/loong_final_sim_x64.bin
```

一键启动控制链，用原控制面板依次进入 **EN → RC → 301 → 82**。在右侧 **SDK** 页连接 8006，选择 TXT 并点击播放。播放时查看关节和 IMU 反馈。点击停止会先结束 SDK 发包，再由 GUI 发送 81 回到站姿。自然播放结束后，如要回正，可在原控制面板按 81。

## 从上位机连真机

以 `ROBOT_IP` 替换为机器人网线地址。使用原 GUI 或遥控完成 **EN → RC → 301 → 82** 后，在 SDK 仓库根目录运行。

```bash
.venv/bin/python examples/read_jntsdk_state.py --robot-ip ROBOT_IP --samples 10
.venv/bin/python examples/play_arms.py /path/to/arms.txt \
  --robot-ip ROBOT_IP --gripper-deg 0 0
```

8006 同时只支持一个客户端。先退出读状态示例或断开仿真的 SDK 页，等接收端释放会话后再启动回放。命令行回放结束时原运控保持最后的上肢目标，按 81 可回到上肢站姿。

同一个 8006 客户端会忽略源时间戳重复或倒退的报文。机器人时钟重置后需断开并重新连接。比赛版接口用 `source_stale` 报告关节、IMU 或运控反馈停更。回放在发包前检查整条轨迹的角度和速度，并在发帧间隔内读取反馈。源数据停更、受控手臂的驱动报错、反馈读取超时或调度超过 0.20 秒时，播放器会停止发包并报错。

## 接口

| 接口 | 用途 |
| --- | --- |
| `openloong.control.JntSdkClient` | 读取 8006 的关节、IMU、遥控键值和主 Plan |
| `openloong.control.ArmTargetClient` | 经 7667 发送 14 个关节和两个握合角目标 |
| `openloong.trajectory` | 规划单臂到点以及读取、校验、调速和播放 TXT 轨迹 |
| `openloong.kinematics` | 用 URDF 定义运动链，计算 FK、雅可比和带限位 IK |

[命令行示例与轨迹格式](examples/README.md)

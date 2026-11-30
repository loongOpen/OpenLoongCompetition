# SDK 示例

在 SDK 仓库根目录运行。安装及仿真入口见 [OpenLoong SDK](../README.md)。

| 文件 | 用途 |
| --- | --- |
| [read_jntsdk_state.py](read_jntsdk_state.py) | 从 UDP 8006 读取逻辑关节、IMU 和主 Plan，每条反馈输出一行 JSON |
| [play_arms.py](play_arms.py) | 离线校验 TXT，或经 UDP 7667 向原生 301/82 回放双臂目标 |
| [plan_arm.py](plan_arm.py) | 给定灵龙 2.0 的目标位置和起始臂位，导出单臂到点的 TXT |
| [solve_ik.py](solve_ik.py) | 基于 URDF 计算 FK 或带限位的 IK，输出 JSON |

## 读取反馈与回放

```bash
.venv/bin/python examples/read_jntsdk_state.py --robot-ip ROBOT_IP --samples 10
.venv/bin/python examples/play_arms.py /path/to/arms.txt
```

将 `/path/to/arms.txt` 替换为自己的轨迹路径。TXT 每行支持 14、31 或 33 列，取前 14 列作为双臂角度，单位是弧度，左臂七轴在前。固定间隔默认 10 ms，用 `--frame-period` 设置秒数。若有配套重定向 JSON，可用 `--timestamps` 读取原视频时间戳。JSON 的 `joint_names` 和 `frames` 应与 TXT 配对，每帧包含 `t_s` 和 `q`。该 JSON 由上层重映射程序生成。

回放按关节范围校验目标，并延长目标速度超过 0.8 rad/s 的片段。实机播放先从实测臂位过渡至轨迹首帧。离线输出的计划时长仅包含轨迹本身。视频时间戳用于建立原始节拍，限速后的时长可能更长。

使用原 GUI 或遥控确认 301 和 82 后，加 `--robot-ip ROBOT_IP --gripper-deg 0 0` 开始发送。两个握合角分别固定应用于左右手，范围为 0–90°，0° 表示张开。反馈中的 Plan 字段确认 301，82 由原运控确认。8006 每次由一个客户端占用，回放会用同一连接读取实测角度并与发送的目标同时输出。结束后用原控制操作切换 81 即可回正。

## 离线运动学

以下命令计算灵龙 2.0 左臂末端的位姿。添加 `--position 0.12 0.30 -0.18` 可求解该位置的逆解，默认沿用 seed 对应的末端姿态。

```bash
.venv/bin/python examples/solve_ik.py --urdf robot/linglong_l_v2/robot.urdf \
  --base-link base_link --end-link left_wrist_yaw_link --seed 0 0.2 0 1.15 0 0 0
```

seed 按 URDF 从基座到末端提供关节值。位置使用基座坐标系，单位为米。转动关节、RPY 为弧度，四元数按 `wxyz` 排列。IK 结果包含 `converged`、关节名和关节角、求解误差。用 `--help` 查看 TCP 偏移、活动关节和位置求解等参数。

## 单臂到点

目标使用 SDK 随包 URDF 的 `base_link` 坐标系，单位为米。来自相机或仿真场景的目标需先转换到该坐标系。默认控制点位于腕部末端，使用 `--tcp-xyz` 可指定腕部坐标系中的工具偏移。只输入位置时求位置逆解。可用 `--quaternion` 指定目标掌向。

```bash
.venv/bin/python examples/plan_arm.py --arm left --position 0.15 0.31 -0.15 \
  --start-q 0 0.2 0 1.15 0 0 0  0 -0.2 0 1.15 0 0 0 \
  --output left_reach.txt
.venv/bin/python examples/play_arms.py left_reach.txt
```

可用 `--robot-ip 127.0.0.1` 替换 `--start-q`，从本机仿真读起始臂位。导出的 TXT 每帧 14 轴、间隔 10 ms，可直接交给 SDK 页或命令行回放。文件头的 `# openloong_moving_arm=left` 或 `right` 指定运动侧。SDK 回放从第一条有效反馈读取另一臂的角度，并在入场和整段动作中保持这组关节目标。更早导出的单臂 TXT 可以重新导出以带上标记。普通双臂 TXT 沿用原有回放方式。腿和腰由原运控维持站姿。回放时将左右握合角设置为起始手形。目标求解失败时，规划器报错并结束。

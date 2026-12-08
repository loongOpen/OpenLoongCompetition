# OpenLoong SDK (`teleop-wbc-competition`)

面向 **玲珑 2.0（LingLong 2.0）** `plan_teleop_wbc`（Plan 301）竞赛场景的纯 Python SDK（仅依赖 `numpy`，支持 Python 3.10+）。

核心包 `src/` 保持清晰的三模块结构：
- `openloong.common`：机器人参数、关节限位与 `TeleopConfig` 配置加载（`Configs`）
- `openloong.control`：按职责拆分为只读反馈 `FeedbackClient`（`feedback_client.py` + `feedback_protocol.py`，UDP `8006`）与遥操作流控 `TeleopClient`（`teleop_client.py` + `teleop_protocol.py`，UDP `7667` 上肢/灵巧手/头部流式控制）
- `openloong.kinematics`：纯 NumPy URDF 正运动学（FK）、空间几何雅可比与零空间阻尼最小二乘逆运动学（IK）

## 架构与职责边界

在 `plan_teleop_wbc`（Plan 301）控制框架下：

1. **下肢站立与行走由运控插件库自主接管**：
   - 进入 `Plan 301` 默认处于行走策略（`35` `LowerZdd`），切换 `34` 进入定点站立策略（`LowerSquat`）；切换上肢 `81` 回归统一预备姿态，`82` 开启外部上肢跟踪。
   - **SDK 不暴露底层电机力矩/位置直写（Plan 23）或下肢步态切换接口**，确保整机下肢平衡安全。
2. **只读反馈 `FeedbackClient` 与流式控制 `TeleopClient`**：
   - **状态读取（UDP `8006`）**：`FeedbackClient`（以及继承自它的 `TeleopClient`）读取 `plan_key` / `plan_name`、IMU、31 轴关节状态（`q, dq, tau, target_q` 与驱动状态码）及左右灵巧手 6+6 通道反馈；内置接收缓冲排空，保证获取最新一帧反馈。
   - **上肢 + 灵巧手 + 头部流式控制（UDP `7667`）**：`TeleopClient.send_upper_body(...)` 支持双臂 14 轴关节角（弧度）、左右灵巧手闭合角 `0~90°`（`0°` 张掌，`90°` 握拢）及可选头部姿态角 `head_angles=(head_yaw, head_pitch)`；内置 `Plan 301` 状态校验、启动五次多项式 $C^2$ 平滑导入、头部零位参考锚定、URDF 位置限位与逐帧角速度限幅。

---

## 安装

```bash
# 虚拟环境或 Conda 环境（可编辑开发模式）
python3 -m pip install -e .

# 或使用安装脚本
./install.sh --python "$(which python3)" --editable
```

---

## 快速上手

在仿真器（`sim_gui`）或真机控制台（`ctrl_gui`）完成 `EN -> RC -> 301 -> 34 -> 82` 后，在终端直接运行实时重映射脚本：

```python
import time
from openloong import Configs, Kinematics, TeleopClient

cfg = Configs.load("linglong2")
kin = Kinematics(cfg)

with TeleopClient("127.0.0.1", configs=cfg) as client:
    client.check_ready()
    for step in range(150):
        # 由单目 RGB 姿态估计 + IK/角度映射得到当前帧 14 轴双臂角与手型开合度
        arm_q = cfg.teleop.stand_arm_pos
        client.send_upper_body(
            arm_q,
            left_gripper_deg=65.0 if step > 50 else 0.0,
            right_gripper_deg=0.0,
            head_angles=(0.15, 0.0),
        )
        time.sleep(0.02)  # 50 Hz
    client.hold(1.0)  # 按 50 Hz 维持终点姿态 1.0 s；停发 500 ms 后运控自动平滑回正至 81
```

若仅需读取 UDP `8006` 状态反馈（兼容任意运控状态），可直接使用 `FeedbackClient`：

```python
from openloong import Configs, FeedbackClient

cfg = Configs.load("linglong2")
with FeedbackClient("127.0.0.1", configs=cfg) as reader:
    state = reader.read_state()
    print(state.plan_key, state.imu.rpy, state.left_fingers)
```

完整接口参数与协议说明见 [docs/API.md](docs/API.md)，独立示例见 [examples/README.md](examples/README.md)。

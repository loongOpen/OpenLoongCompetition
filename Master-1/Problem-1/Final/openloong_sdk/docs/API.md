# OpenLoong SDK 0.16 API 参考（`teleop-wbc-competition`）

本分支仅暴露 **UDP `8006` 只读状态反馈（`FeedbackClient`）**、**UDP `7667` 上肢 + 灵巧手 + 头部流式控制（`TeleopClient`）** 与 **URDF 运动学解算（`Kinematics`）**。下肢站立（`34`）与行走（`35`）完全由运控插件库 `plan_teleop_wbc`（Plan 301）自主控制。

SDK 核心包由三个子包组成：
- `openloong.common`：`Configs`, `ConfigError`, `JointLimits`, `TeleopConfig`
- `openloong.control`：
  - `types.py`：状态与连接数据类（`JntSdkState`, `ImuState`, `MotorsState`, `FingersState`, `JointConnection` 等）
  - `feedback_protocol.py` + `feedback_client.py`：UDP `8006` 只读状态解码 `decode_jntsdk_state` 与只读客户端 `FeedbackClient`
  - `teleop_protocol.py` + `teleop_client.py`：UDP `7667` `MocapFrame` / 头部四元数编解码与遥操作客户端 `TeleopClient`
- `openloong.kinematics`：`Kinematics`, `KinematicChain`, `Pose`, `IKResult`, `KinematicsError`, `solve_ik`

---

## 1. 配置加载（`openloong.common`）

### `Configs.load(model: str = "linglong2", *, robots_dir: str | Path | None = None) -> Configs`

加载 `configs/robots/<model>/param.json` 与 `robot.urdf`，并与 URDF 机械限位交叉取交集：
- `cfg.joint_order: tuple[str, ...]`：整机 31 轴逻辑关节名顺序（`[0:7]` 左臂、`[7:14]` 右臂、`[14:19]` 头腰、`[19:31]` 双腿只读反馈槽位）。
- `cfg.limits: JointLimits`：`q_lower`, `q_upper`, `dq_max`, `tau_max`。
- `cfg.teleop: TeleopConfig`：`feedback_port = 8006`、`command_port = 7667`、`plan_key = 301`、`plan_name = "teleopWBC"`、`arm_send_hz = 50.0`、`arm_max_speed_rad_s = 0.8`、`head_max_speed_rad_s = 1.0`、`head_q_lower = (-0.6, -0.4)`、`head_q_upper = (0.6, 0.65)`、`stand_arm_pos`（14 轴预备姿态）。
- `cfg.joint_index(name: str) -> int`、`cfg.with_limits(...) -> Configs`、`cfg.with_chain(...) -> Configs`。

---

## 2. 状态反馈与遥操作客户端（`FeedbackClient` / `TeleopClient`）

### 2.1 只读反馈基类 `FeedbackClient`（UDP `8006`）

```python
FeedbackClient(
    host: str | JointConnection,
    port: int | None = None,         # UDP 反馈端口，默认读取 cfg.teleop.feedback_port (8006)
    *,
    configs: Configs | None = None,
    timeout: float = 1.0,
)
```

- `read_state() -> JntSdkState`：排空旧缓冲帧并返回最新整机状态（`timestamp`, `plan_key`, `plan_name`, `imu`, `q`, `dq`, `tau`, `target_q`, `driver_state`, `driver_error`, `fingers`）。
- `read_motors()`, `read_motor(joint)`, `read_imu()`, `read_fingers()`, `read_finger(side, index)`。

### 2.2 Plan 301 遥操作流控客户端 `TeleopClient`（继承 `FeedbackClient`，UDP `8006` + `7667`）

```python
TeleopClient(
    host: str | JointConnection,
    port: int | None = None,           # UDP 反馈端口，默认读取 cfg.teleop.feedback_port (8006)
    *,
    command_port: int | None = None,   # UDP 控制端口，默认读取 cfg.teleop.command_port (7667)
    configs: Configs | None = None,
    timeout: float = 1.0,
    max_speed_rad_s: float | None = None,
    head_max_speed_rad_s: float | None = None,
    lead_in_min_s: float = 0.4,
    max_feedback_gap_s: float = 0.20,
    clamp_to_limits: bool = True,
)
```

- `client.check_ready() -> JntSdkState`：读取最新 UDP `8006` 反馈并校验处于 `Plan 301`、无运行故障与上肢 16 轴（双臂 14 + 头部 2）驱动报错。
- `client.send_upper_body(arm_angles, *, left_gripper_deg=0.0, right_gripper_deg=0.0, head_angles=None, dt_s=None) -> dict`：
  1. 自动校验 UDP `8006` 最新反馈、`plan_key == 301` 与上肢驱动健康状态；
  2. 首帧自动从当前实测双臂角生成五次多项式 $C^2$ 平滑导入；
  3. 启用 `head_angles=(head_yaw, head_pitch)` 时自动在前 2 帧发送 `(0.0, 0.0)` 完成 `plan_teleop_wbc` 头部零位四元数锚定（运控默认 `picoHeadFollowEnable=1,0` 开启 `head_yaw` 水平偏航跟随）；
  4. 对双臂与头部施加 URDF 位置限位与逐帧最大角速度限幅；
  5. 发送 UDP `7667` `MocapFrame` 并返回本周期状态字典（`elapsed_s`, `feedback_timestamp`, `target_q`, `actual_q`, `gripper_deg`, `head_q`, `imu_rpy`）。
- `client.hold(duration_s: float, *, stop=None) -> None`：按 `arm_send_hz`（`50 Hz`）持续流式维持当前姿态 `duration_s` 秒（原生 `plan_teleop_wbc` 停发超过 `picoTimeoutMs=500ms` 后会自动平滑退出 `82` 回正至 `81`）。
- `client.send_mocap_frame(angles, *, left_gripper_deg=0.0, right_gripper_deg=0.0, head_angles=None, ...) -> MocapFrame`：底层单帧发送接口。
- `client.reset_stream() -> None`：重置平滑导入与头部零位锚定状态。

---

## 3. 运动学解算（`openloong.kinematics`）

- `Pose(position, quaternion)` / `Pose.from_rpy(xyz, rpy)` / `Pose.from_matrix(mat, orthogonalize=False)`（四元数顺序 `(w, x, y, z)`）。
- `Kinematics(cfg)`：`forward(q, ...)`、`joint_pose(joint, q, ...)`、`link_pose(link, q, ...)`、`inverse(seed, targets, ...)`。
- `solve_ik(chain, target, seed, ...)`：单链阻尼最小二乘逆运动学求解器。

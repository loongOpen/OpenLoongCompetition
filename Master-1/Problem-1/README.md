# 赛题一：工厂警示取货与方向引导动作复刻（Master-1 / Problem-1）

## 1. 赛题概述

在智能制造与仓储物流场景中，人形机器人需要通过直观、标准的肢体语言完成现场人员警示、取货示范与转运方向引导。本赛题要求参赛队伍基于**单目 RGB 参考视频**（如 [`Final/Factory-Scenario-Reference.mp4`](Final/Factory-Scenario-Reference.mp4) 及现场评测视频），实时完成**人体三维姿态估计 -> 机器人运动学重映射（Retargeting） -> 机器人在线执行**全链路闭环，驱动**玲珑 2.0（LingLong 2.0）**人形机器人在固定站姿下空手复刻全部引导动作。

---

## 2. 任务内容与评分标准（满分 100 分）

| 模块 | 分值 | 动作要求与考察重点 |
| --- | --- | --- |
| **任务一：停止警示** | **30 分** | 机器人面向前方，**右臂高举过头、肘部接近伸直、掌心朝前张开并稳定保持**，左臂自然下垂；警示结束后平滑恢复至统一预备姿态（`81`）。重点考察：举臂高度、肘腕伸展度、掌心朝向、保持稳定性及回正平滑度。 |
| **任务二：取货动作引导** | **30 分** | 机器人**左臂向前伸出并下探**至模拟取货位置，**手部由张掌切换为抓握状手型并上提**，随后**屈肘收回至体前**（全程为空手模拟，无真实物体抓取）。重点考察：前伸下探方向准确性、肩-肘-腕协调性、**手型开合过渡自然度**及收回路径。 |
| **任务三：转运方向引导** | **30 分** | 机器人面向被引导方，**右臂向右侧水平伸出至约肩高、掌心向下**指示转运方向；随后**按参考视频节奏屈肘收回并再次向右水平伸出引导**。重点考察：侧平举高度与方向、掌心朝向、往复引导节奏与视频同步性。 |
| **整体效果综合评审** | **10 分** | 考察**RGB 姿态估计 + 动作重映射 + 运控执行**全链路完整性、整机站立平衡稳定性、动作平滑连贯性（无剧烈抖动或突变超限）。 |

### 评测规则与红线要求

1. **演示机会**：每支参赛队伍拥有 **2 次**完整演示机会，取单次总分较高的一次作为最终成绩。
2. **禁止分类触发预存轨迹**：**严禁将赛题退化为“视频动作分类识别 + 触发固定预录轨迹回放”**。参赛系统必须从输入 RGB 视频流中连续提取人体姿态并重映射为机器人关节与手部指令。
3. **统一时间基准**：评测全程在同一连续时间轴下运行，重映射输出应与视频节奏保持实时一致，不得通过人为大段平移时间轴来掩盖滞后。
4. **整机安全边界**：下肢站立平衡与行走统一由运控插件库 `plan_teleop_wbc`（Plan 301）控制；参赛程序仅通过 SDK 开放的 **UDP `7667` 接口**控制上肢双臂（14 轴）、左右灵巧手（开合角 `0~90°`）及可选头部姿态，并通过 **UDP `8006` 接口**只读获取整机状态反馈。

---

## 3. 目录结构

```text
Master-1/Problem-1/
├── README.md                              # 本赛题规则、运控流程与开发说明
└── Final/
    ├── Factory-Scenario-Reference.mp4     # 工厂场景参考动作视频
    ├── sim_gui/
    │   └── loong_final_sim_x64.bin        # 官方自包含 MuJoCo 仿真与运控 GUI 程序（Linux x86_64）
    ├── openloong_sdk/                     # 竞赛专用 OpenLoong SDK（teleop-wbc-competition 分支）
    │   ├── configs/robots/linglong2/      # 玲珑 2.0 31 轴参数配置 param.json 与 robot.urdf
    │   ├── src/                           # common + control (FeedbackClient / TeleopClient) + kinematics 三模块核心库
    │   ├── examples/                      # 独立命令行示例（实时流式重映射与 TXT 轨迹播放）
    │   └── docs/API.md                    # SDK 详细 API 参考
    └── retarget_baseline/                 # 单目视频实时重映射基线参考框架
        ├── README.md
        └── run_video_retarget.py
```

---

## 4. `plan_teleop_wbc`（Plan 301）运控模式与操作流程

### 4.1 启动仿真器与切换控制状态

在 Linux `x86_64` 桌面环境下运行官方仿真器：

```bash
./Master-1/Problem-1/Final/sim_gui/loong_final_sim_x64.bin
```

在仿真控制面板中按顺序执行以下状态切换：

1. **`EN`**：电机使能；
2. **`RC`**：复位站起，待机器人稳定站立后释放仿真悬挂支撑；
3. **`301`**：切入 **`plan_teleop_wbc`** 全身遥操作控制插件（进入 `301` 时下肢默认处于 `35` 行走策略）；
4. **`34`**：切换下肢至**定点站立平衡模式**（赛题一固定站姿演示推荐使用 `34`；若需步态移动可按 `35` 切回行走模式，下肢 `34`/`35` 切换不会中断上肢模式）；
5. **`82`**：开启上肢外部跟踪模式，监听本地 **UDP `7667`** 的上肢 + 灵巧手 + 头部指令；
6. **`81`**：回归统一预备姿态（上肢平滑插值回正至 `[0, 0.2, 0, 1.15, 0, 0, 0,  0, -0.2, 0, 1.15, 0, 0, 0]` rad）。

> **超时保护说明**：进入 `82` 后，若运控连续 `500ms`（`picoTimeoutMs`）未收到 `7667` 新帧，会自动平滑退出 `82` 回正至 `81` 预备姿态。若需在动作终点维持定格，可调用 `client.hold(duration_s)` 按 `50 Hz` 持续发送保持帧；停止发包或按 `81` 即可平滑回正。

### 4.2 坐标系、关节顺序与手部约定

- **基座坐标系 `base_link`**：`+X` 朝机器人正前方，`+Y` 朝机器人左侧，`+Z` 竖直向上（右手系，单位：米）。
- **上肢 14 轴顺序（单位：弧度 `rad`）**：
  - 左臂 `[0:7]`：`left_shoulder_pitch`, `left_shoulder_roll`, `left_shoulder_yaw`, `left_elbow`, `left_wrist_roll`, `left_wrist_pitch`, `left_wrist_yaw`
  - 右臂 `[7:14]`：`right_shoulder_pitch`, `right_shoulder_roll`, `right_shoulder_yaw`, `right_elbow`, `right_wrist_roll`, `right_wrist_pitch`, `right_wrist_yaw`
- **灵巧手开合角（单位：度 `deg`）**：
  - `left_gripper_deg`、`right_gripper_deg` 范围均为 **`[0.0, 90.0]`**：
    - `0.0°`：五指完全张开（适用于任务一掌心朝前停止警示、任务三掌心向下方向引导）；
    - `65.0° ~ 90.0°`：五指抓握闭合（适用于任务二取货引导中的抓握上提阶段）。
- **可选头部姿态角（单位：弧度 `rad`）**：
  - `head_angles=(head_yaw, head_pitch)`：运控默认配置开启 `head_yaw` 水平偏航跟随（`[-0.6, 0.6]` rad），`head_pitch` 保持锁定零位。

---

## 5. SDK 安装与开发指南

### 5.1 安装 SDK

```bash
cd Master-1/Problem-1/Final/openloong_sdk
./install.sh --python "$(which python3)" --editable
```

### 5.2 方式 A：实时流式重映射（评测推荐架构）

参赛算法在读取每一帧 RGB 图像并完成 3D 姿态估计与运动学重映射后，直接调用 `TeleopClient.send_upper_body(...)` 实时推送至 UDP `7667`：

```python
from openloong import Configs, Kinematics, TeleopClient

cfg = Configs.load("linglong2")
kin = Kinematics(cfg)

with TeleopClient("127.0.0.1", configs=cfg) as client:
    client.check_ready()
    for video_frame, timestamp_s in video_reader:
        # 1. 单目 RGB 3D 人体姿态与手势估计
        # 2. 映射到玲珑 2.0 双臂 14 轴关节角 + 左右手开合角 (0~90°) + 可选头部角
        arm_q, left_grip_deg, right_grip_deg, head_q = retarget_model(video_frame, kin)
        # 3. 自动执行 Plan 301 状态检查、首帧五次多项式平滑导入、限位与限速保护并发送
        client.send_upper_body(
            arm_q,
            left_gripper_deg=left_grip_deg,
            right_gripper_deg=right_grip_deg,
            head_angles=head_q,
        )
    client.hold(0.5)  # 可选：维持末帧 0.5 s，停止发送 500 ms 后自动平滑回正至 81
```

完整可运行模板请参考 [`Final/retarget_baseline/run_video_retarget.py`](Final/retarget_baseline/run_video_retarget.py)，更多接口细节请参阅 [`Final/openloong_sdk/docs/API.md`](Final/openloong_sdk/docs/API.md)。

# 示例脚本说明（`plan_teleop_wbc` 竞赛分支）

本分支面向 **`plan_teleop_wbc`（Plan 301）**：
- **下肢控制**：站立（`34`）与行走（`35`）完全由插件库 `plan_teleop_wbc` 接管，SDK 不暴露下肢或底层关节写接口。
- **客户端分工**：
  - `FeedbackClient`：通过 UDP `8006` 只读接收整机 31 轴关节状态、IMU 及手指反馈（`reader.read_state()`）；
  - `TeleopClient`（继承 `FeedbackClient`）：在运控进入 `Plan 301` 并切换上肢 `82` 模式后，通过 UDP `7667` 发送双臂 14 轴关节角（弧度）、左右灵巧手闭合角（`0~90°`）及可选头部姿态角 `(head_yaw, head_pitch)`（`client.send_upper_body(...)`）。

## 1. 实时流式发送上肢 + 手部 + 头部重映射指令（`stream_retarget.py`）

离线预演（无需启动仿真器）：

```bash
python3 examples/stream_retarget.py --offline --with-head
```

在线流式发送至 `127.0.0.1:7667`（请先在仿真器或 `ctrl_gui` 完成 `EN -> RC -> 301 -> 34 -> 82`）：

```bash
python3 examples/stream_retarget.py --robot-ip 127.0.0.1 --duration-s 5.0 --with-head
```

## 2. 读取 TXT 轨迹并播放（`play_txt.py`，支持 14/16/18/31/33 列）

- **14 列**：双臂 14 轴角度（`rad`），可通过 `--gripper-deg LEFT RIGHT` 指定固定手部闭合角；
- **16 列**：双臂 14 轴角度（`rad`）+ 左右手闭合角（`0~90°`）；
- **18 列**：双臂 14 轴角度（`rad`）+ 头部 `head_yaw, head_pitch`（`rad`）+ 左右手闭合角（`0~90°`）；
- **31 / 33 列**：整机录制 TXT（取前 14 列双臂角，33 列自动提取末尾 2 列手部角，加 `--use-head` 可同时提取第 15、16 列头部角）。

离线限位与时长校验（省略 `--robot-ip`）：

```bash
python3 examples/play_txt.py /path/to/motion.txt
```

在线连接仿真或真机平滑导入并播放：

```bash
python3 examples/play_txt.py /path/to/motion.txt --robot-ip 127.0.0.1 --hold-s 1.0
```

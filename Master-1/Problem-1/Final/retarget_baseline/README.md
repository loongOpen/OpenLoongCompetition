# 赛题一单目 RGB 视频实时重映射基线（`retarget_baseline`）

本目录提供赛题一（工厂警示取货与方向引导动作复刻）的端到端实时流式重映射骨架 [`run_video_retarget.py`](run_video_retarget.py)，打通了：

1. **按原视频真实时间戳读取 RGB 帧**（优先使用 `opencv-python`，未安装时自动回退至系统 `ffprobe` + `ffmpeg` 管道解码）；
2. **人体上肢 + 手部姿态估计插件接口**（内置 `MediaPipePoseEstimator`，同时兼容新版 `mediapipe.tasks` `PoseLandmarker` + `HandLandmarker` 与旧版 `mp.solutions`，首次运行自动缓存 `.task` 权重；参赛队可直接替换为 RTMPose3D、ViTPose、WHAM、HaMeR 等更高精度的身体+手部联合估计模型）；
3. **灵龙2.0 运动学重映射器（`LingLongUpperBodyRetargeter`）**：
   - 将人体肩-肘-腕三维方向向量按灵龙2.0 上臂/前臂真实连杆长度缩放至 `base_link` 笛卡尔空间；
   - 结合腕部姿态与零空间自然姿态正则（`posture_target` / `posture_weight`）调用 `openloong.Kinematics` 求解 14 轴双臂角；
   - 同步映射左右手开合度 `[0, 1] -> [0°, 90°]` 与头部水平偏航角 `head_yaw`；
4. **实时流式执行与可选 JSON 诊断日志**：
   - 在线模式（`--robot-ip 127.0.0.1` 或真机 IP）：内置 `50 Hz` 独立后台发包线程调用 `TeleopClient.send_upper_body(...)`，既解耦前端视觉推理耗时波动，又能在视频黑屏转场期间维持 `82` 心跳不断流并自动平滑回正预备站姿；
   - 诊断日志（`--save-json`）：可选将每帧重映射结果与视频时间戳记录为 JSON，便于离线复盘曲线。

## 快速验证

### 1. 离线运动学重映射链路自检（无需启动仿真或安装视觉库）

```bash
python3 Master-1/Problem-1/Final/retarget_baseline/run_video_retarget.py \
    --demo-kinematic --with-head --save-json /tmp/demo_retarget_log.json
```

### 2. 读取参考视频并在线流式驱动仿真或真机

1. 启动 [`../sim_gui/loong_final_sim_x64.bin`](../sim_gui/loong_final_sim_x64.bin)（或真机 `ctrl_gui`），依次切换 **`EN -> RC -> 301 -> 34 -> 82`**；
2. 安装视觉姿态估计依赖（如 `pip install opencv-python mediapipe`，或在 `PoseEstimator` 接口中接入自研模型）；
3. 在终端启动实时视频重映射流：

```bash
python3 Master-1/Problem-1/Final/retarget_baseline/run_video_retarget.py \
    --video Master-1/Problem-1/Final/Factory-Scenario-Reference.mp4 \
    --robot-ip 127.0.0.1
```

> **参赛提示**：基线中的 `MediaPipePoseEstimator` 仅演示单目关键点接入流程。针对赛题一中的**掌心朝前停止警示**、**取货抓握闭合过渡**与**掌心向下侧平举引导**，建议结合手部 21 关键点（如 MediaPipe Hands / HaMeR / RTMPose WholeBody）精确估计前臂旋前/旋后（wrist roll/pitch/yaw）与手掌开合度。

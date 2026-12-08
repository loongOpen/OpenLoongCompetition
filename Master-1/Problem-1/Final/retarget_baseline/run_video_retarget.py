#!/usr/bin/env python3
"""赛题一基线模板：单目 RGB 视频实时姿态估计 -> 玲珑 2.0 运动学重映射 -> Plan 301/82 (UDP 7667) 流式执行。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Iterator, Protocol

import numpy as np

_FINAL_DIR = Path(__file__).resolve().parents[1]
_SDK_ROOT = _FINAL_DIR / "openloong_sdk"
if "openloong" not in sys.modules and (_SDK_ROOT / "tools" / "source_import.py").is_file():
    sys.path.insert(0, str(_SDK_ROOT))
    from tools.source_import import load_source_package

    load_source_package(_SDK_ROOT)

from openloong import (
    ARM_JOINT_NAMES,
    Configs,
    Kinematics,
    Pose,
    TeleopClient,
)


@dataclass(frozen=True)
class HumanUpperBodyObservation:
    """单帧人体上肢观测（均已转换至机器人 base_link 朝向约定：+X 前, +Y 左, +Z 上）。"""

    timestamp_s: float
    left_upper_dir: tuple[float, float, float]   # 左肩 -> 左肘 单位向量
    left_fore_dir: tuple[float, float, float]    # 左肘 -> 左腕 单位向量
    right_upper_dir: tuple[float, float, float]  # 右肩 -> 右肘 单位向量
    right_fore_dir: tuple[float, float, float]   # 右肘 -> 右腕 单位向量
    left_wrist_rpy: tuple[float, float, float] | None = None
    right_wrist_rpy: tuple[float, float, float] | None = None
    left_hand_closure: float = 0.0   # 0.0 = 张开手掌, 1.0 = 抓握闭合
    right_hand_closure: float = 0.0  # 0.0 = 张开手掌, 1.0 = 抓握闭合
    head_yaw_rad: float = 0.0


class PoseEstimator(Protocol):
    """人体姿态估计器接口：参赛队伍可在此接入 RTMPose3D / ViTPose / WholeBody / HaMeR 等模型。"""

    def estimate(self, rgb_frame: np.ndarray, timestamp_s: float) -> HumanUpperBodyObservation | None:
        ...


def _unit(vec: np.ndarray, fallback: tuple[float, float, float]) -> tuple[float, float, float]:
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm < 1e-6:
        return fallback
    u = vec / norm
    return (float(u[0]), float(u[1]), float(u[2]))


class MediaPipePoseEstimator:
    """可选 MediaPipe Pose/Holistic 接入示例（面向镜头的人物镜像为机器人同侧肢体）。"""

    def __init__(self) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "未检测到 mediapipe，请先安装 `pip install mediapipe opencv-python`，"
                "或在 run_video_retarget.py 中接入您的自定义 3D 姿态估计模型（也可加 --demo-kinematic 进行无模型链路自检）。"
            ) from exc
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def estimate(self, rgb_frame: np.ndarray, timestamp_s: float) -> HumanUpperBodyObservation | None:
        res = self._pose.process(rgb_frame)
        if not res.pose_world_landmarks:
            return None
        lm = res.pose_world_landmarks.landmark

        # MediaPipe world 坐标：+X 向画面右, +Y 向下, +Z 朝向相机。
        # 当演示者正对相机时，转换到机器人自身坐标系 (+X 前, +Y 左, +Z 上)：
        def to_robot_vec(a_idx: int, b_idx: int) -> np.ndarray:
            dx = lm[b_idx].x - lm[a_idx].x
            dy = lm[b_idx].y - lm[a_idx].y
            dz = lm[b_idx].z - lm[a_idx].z
            return np.array([-dz, dx, -dy], dtype=float)

        # 演示者面对镜头：若采用同解剖侧映射（演示者左臂 -> 机器人左臂），直接读取 11/13/15 与 12/14/16
        l_upper = _unit(to_robot_vec(11, 13), (0.0, 0.1, -1.0))
        l_fore = _unit(to_robot_vec(13, 15), (0.8, 0.0, -0.6))
        r_upper = _unit(to_robot_vec(12, 14), (0.0, -0.1, -1.0))
        r_fore = _unit(to_robot_vec(14, 16), (0.8, 0.0, -0.6))

        # 利用鼻尖与双肩连线粗略估计头部水平偏航角（参赛队可替换为 6D 头部姿态估计）
        nose_x = -(lm[0].z - 0.5 * (lm[11].z + lm[12].z))
        nose_y = lm[0].x - 0.5 * (lm[11].x + lm[12].x)
        head_yaw = max(-0.5, min(0.5, math.atan2(nose_y, max(0.05, nose_x))))

        # 手指闭合度占位（建议接入 MediaPipe Hands / WholeBody 21 关键点指尖-掌心距离比）
        l_pinky_idx = np.linalg.norm(to_robot_vec(15, 19))
        l_closure = float(np.clip((0.09 - l_pinky_idx) / 0.05, 0.0, 1.0))
        return HumanUpperBodyObservation(
            timestamp_s=timestamp_s,
            left_upper_dir=l_upper,
            left_fore_dir=l_fore,
            right_upper_dir=r_upper,
            right_fore_dir=r_fore,
            left_hand_closure=l_closure,
            right_hand_closure=0.0,
            head_yaw_rad=head_yaw,
        )


class LingLongUpperBodyRetargeter:
    """将人体肩-肘-腕骨骼方向与手势重映射为玲珑 2.0 上肢 14 轴关节角 + 手部开合角。"""

    def __init__(self, cfg: Configs | None = None) -> None:
        self.cfg = Configs.load("linglong2") if cfg is None else cfg
        self.kin = Kinematics(self.cfg)
        self.arm_slots = tuple(self.cfg.joint_index(name) for name in ARM_JOINT_NAMES)
        self._q_prev = list(self.cfg.init_pos)

        # 从 URDF 自动提取玲珑 2.0 左右肩关节在 base_link 下的位置与上臂/前臂几何长度
        zero_q = [0.0] * len(self.cfg.joint_order)
        self._shoulder_pos = {}
        self._upper_len = {}
        self._fore_len = {}
        for side in ("left", "right"):
            p_sh = np.array(self.kin.joint_pose(f"{side}_shoulder_pitch", zero_q).position)
            p_el = np.array(self.kin.joint_pose(f"{side}_elbow", zero_q).position)
            p_wr = np.array(self.kin.forward(zero_q, chains=f"{side}_arm")[f"{side}_arm"].position)
            self._shoulder_pos[side] = p_sh
            self._upper_len[side] = float(np.linalg.norm(p_el - p_sh))
            self._fore_len[side] = float(np.linalg.norm(p_wr - p_el))

    def step(self, obs: HumanUpperBodyObservation) -> tuple[tuple[float, ...], float, float, tuple[float, float]]:
        l_target = (
            self._shoulder_pos["left"]
            + self._upper_len["left"] * np.asarray(obs.left_upper_dir)
            + self._fore_len["left"] * np.asarray(obs.left_fore_dir)
        )
        r_target = (
            self._shoulder_pos["right"]
            + self._upper_len["right"] * np.asarray(obs.right_upper_dir)
            + self._fore_len["right"] * np.asarray(obs.right_fore_dir)
        )

        cur_poses = self.kin.forward(self._q_prev, chains=("left_arm", "right_arm"))
        l_pose = (
            Pose.from_rpy(l_target, obs.left_wrist_rpy)
            if obs.left_wrist_rpy is not None
            else Pose(l_target, cur_poses["left_arm"].quaternion)
        )
        r_pose = (
            Pose.from_rpy(r_target, obs.right_wrist_rpy)
            if obs.right_wrist_rpy is not None
            else Pose(r_target, cur_poses["right_arm"].quaternion)
        )
        pos_only = []
        if obs.left_wrist_rpy is None:
            pos_only.append("left_arm")
        if obs.right_wrist_rpy is None:
            pos_only.append("right_arm")

        solved = self.kin.inverse(
            self._q_prev,
            {"left_arm": l_pose, "right_arm": r_pose},
            position_only=pos_only,
            posture_target=self.cfg.init_pos,
            posture_weight=0.08,
            max_iterations=80,
        )
        self._q_prev = list(solved)
        arm_q = tuple(float(solved[i]) for i in self.arm_slots)
        left_deg = float(np.clip(obs.left_hand_closure, 0.0, 1.0) * 90.0)
        right_deg = float(np.clip(obs.right_hand_closure, 0.0, 1.0) * 90.0)
        head_q = (float(np.clip(obs.head_yaw_rad, -0.6, 0.6)), 0.0)
        return arm_q, left_deg, right_deg, head_q


def iter_video_rgb_frames(video_path: Path, target_fps: float = 30.0) -> Iterator[tuple[np.ndarray, float]]:
    """优先通过 OpenCV 解码视频帧，若环境无 cv2 则自动回退至 ffprobe + ffmpeg。"""
    try:
        import cv2  # type: ignore
    except ImportError:
        cv2 = None

    if cv2 is not None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频文件: {video_path}")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
        stride = max(1, round(src_fps / target_fps))
        idx = 0
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                if idx % stride == 0:
                    t_s = idx / src_fps
                    yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), t_s
                idx += 1
        finally:
            cap.release()
        return

    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    if not ffprobe or not ffmpeg:
        raise RuntimeError("请安装 opencv-python 或系统 ffmpeg 以读取 MP4 视频")
    meta = json.loads(subprocess.check_output([
        ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "json", str(video_path),
    ], text=True))
    width = int(meta["streams"][0]["width"])
    height = int(meta["streams"][0]["height"])
    frame_bytes = width * height * 3
    proc = subprocess.Popen(
        [ffmpeg, "-v", "error", "-i", str(video_path), "-vf", f"fps={target_fps}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
    )
    assert proc.stdout is not None
    idx = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 3))
            yield frame, idx / target_fps
            idx += 1
    finally:
        proc.stdout.close()
        proc.wait()


def _demo_kinematic_observations(fps: float = 50.0) -> Iterator[HumanUpperBodyObservation]:
    """无视觉依赖的链路自检：连续生成覆盖停止警示 -> 取货抓握 -> 右侧引导的合成骨骼向量。"""
    total_s = 6.0
    steps = round(total_s * fps)
    for k in range(steps + 1):
        t = k / fps
        if t < 2.0:
            # 阶段 1：右臂上举停止警示，手掌张开
            s = math.sin(0.5 * math.pi * min(1.0, t / 1.0))
            r_up = _unit(np.array([0.25 * s, -0.15, -1.0 + 1.65 * s]), (0.0, -0.15, -1.0))
            r_fo = _unit(np.array([0.35 * (1 - s) + 0.15 * s, -0.05, 0.85 * s - 0.5 * (1 - s)]), (0.5, 0.0, 0.5))
            obs = HumanUpperBodyObservation(
                timestamp_s=t,
                left_upper_dir=_unit(np.array([0.05, 0.15, -0.98]), (0.0, 0.15, -1.0)),
                left_fore_dir=_unit(np.array([0.75, 0.0, 0.65]), (0.75, 0.0, 0.65)),
                right_upper_dir=r_up,
                right_fore_dir=r_fo,
                left_hand_closure=0.0,
                right_hand_closure=0.0,
                head_yaw_rad=0.0,
            )
        elif t < 4.0:
            # 阶段 2：左臂前伸下探 -> 抓握闭合 -> 屈肘收回
            u = (t - 2.0) / 2.0
            reach = math.sin(math.pi * u)
            grasp = 1.0 if u >= 0.45 else 0.0
            l_up = _unit(np.array([0.55 * reach, 0.10, -0.85 + 0.20 * reach]), (0.0, 0.15, -1.0))
            l_fo = _unit(np.array([0.85, -0.10 * reach, -0.25 * reach + 0.45 * (1 - reach)]), (0.8, 0.0, 0.4))
            obs = HumanUpperBodyObservation(
                timestamp_s=t,
                left_upper_dir=l_up,
                left_fore_dir=l_fo,
                right_upper_dir=_unit(np.array([0.05, -0.15, -0.98]), (0.0, -0.15, -1.0)),
                right_fore_dir=_unit(np.array([0.75, 0.0, 0.65]), (0.75, 0.0, 0.65)),
                left_hand_closure=0.85 * grasp,
                right_hand_closure=0.0,
                head_yaw_rad=0.15 * reach,
            )
        else:
            # 阶段 3：右臂向右侧水平伸出引导，掌心向下张开
            u = (t - 4.0) / 2.0
            wave = abs(math.sin(math.pi * u))
            r_up = _unit(np.array([0.15, -0.20 - 0.75 * wave, -0.95 + 0.85 * wave]), (0.0, -0.2, -1.0))
            r_fo = _unit(np.array([0.30 * (1 - wave) + 0.10 * wave, -0.85 * wave, 0.55 * (1 - wave)]), (0.3, -0.8, 0.0))
            obs = HumanUpperBodyObservation(
                timestamp_s=t,
                left_upper_dir=_unit(np.array([0.05, 0.15, -0.98]), (0.0, 0.15, -1.0)),
                left_fore_dir=_unit(np.array([0.75, 0.0, 0.65]), (0.75, 0.0, 0.65)),
                right_upper_dir=r_up,
                right_fore_dir=r_fo,
                left_hand_closure=0.0,
                right_hand_closure=0.0,
                head_yaw_rad=-0.25 * wave,
            )
        yield obs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path, help="输入单目 RGB 视频路径（如 Factory-Scenario-Reference.mp4）")
    src.add_argument("--demo-kinematic", action="store_true", help="运行内置无视觉依赖的三阶段运动学链路自检")
    parser.add_argument("--robot-ip", help="在线发送至已进入 Plan 301/82 的仿真或实机 IP（如 127.0.0.1）")
    parser.add_argument("--fps", type=float, default=30.0, help="视频抽帧与重映射频率（Hz），默认 30.0")
    parser.add_argument("--with-head", action="store_true", help="同时重映射并发送头部 head_yaw 角度")
    parser.add_argument("--hold-s", type=float, default=0.5, help="视频结束后继续维持末帧姿态的秒数，默认 0.5")
    parser.add_argument("--save-json", type=Path, help="可选：保存带原视频时间戳 t_s 的重映射诊断 JSON 日志")
    args = parser.parse_args(argv)

    cfg = Configs.load("linglong2")
    retargeter = LingLongUpperBodyRetargeter(cfg)
    frames_log: list[dict[str, object]] = []

    def observation_stream() -> Iterator[HumanUpperBodyObservation]:
        if args.demo_kinematic:
            yield from _demo_kinematic_observations(fps=args.fps)
            return
        estimator = MediaPipePoseEstimator()
        for rgb, t_s in iter_video_rgb_frames(args.video, target_fps=args.fps):
            obs = estimator.estimate(rgb, t_s)
            if obs is not None:
                yield obs

    client = TeleopClient(args.robot_ip, configs=cfg) if args.robot_ip else None

    try:
        wall_start: float | None = None
        source_t0: float | None = None
        last_rel_t = -1.0

        for obs in observation_stream():
            if source_t0 is None:
                source_t0 = obs.timestamp_s
                wall_start = time.monotonic()
            rel_t = obs.timestamp_s - source_t0
            if rel_t <= last_rel_t:
                continue
            last_rel_t = rel_t

            arm_q, l_deg, r_deg, head_q = retargeter.step(obs)
            entry: dict[str, object] = {
                "t_s": round(obs.timestamp_s, 6),
                "q": [round(v, 6) for v in arm_q],
                "gripper_deg": [round(l_deg, 3), round(r_deg, 3)],
            }
            if args.with_head:
                entry["head_q"] = [round(head_q[0], 6), round(head_q[1], 6)]
            frames_log.append(entry)

            if client is not None:
                assert wall_start is not None
                wait_s = (wall_start + rel_t) - time.monotonic()
                if wait_s > 0:
                    time.sleep(wait_s)
                client.send_upper_body(
                    arm_q,
                    left_gripper_deg=l_deg,
                    right_gripper_deg=r_deg,
                    head_angles=head_q if args.with_head else None,
                )

        if client is not None:
            client.hold(args.hold_s)
    finally:
        if client is not None:
            client.close()

    if not frames_log:
        parser.exit(1, "未提取到任何有效人体姿态帧\n")

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(
            json.dumps({"joint_names": list(ARM_JOINT_NAMES), "frames": frames_log}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print(json.dumps({
        "mode": "online_stream" if args.robot_ip else "offline_retarget",
        "frames": len(frames_log),
        "duration_s": round(last_rel_t, 3),
        "saved_json": str(args.save_json) if args.save_json else None,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

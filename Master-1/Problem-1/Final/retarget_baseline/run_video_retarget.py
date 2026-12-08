#!/usr/bin/env python3
"""赛题一基线模板：单目 RGB 视频实时姿态估计 -> 灵龙2.0 运动学重映射 -> Plan 301/82 (UDP 7667) 流式执行。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Iterator, Protocol
import urllib.request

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
    solve_ik,
)

_POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
_HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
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


def _ensure_cached_model(url: str, local_override: Path | None, filename: str) -> Path:
    if local_override is not None:
        if not local_override.is_file():
            raise FileNotFoundError(f"指定的模型文件不存在: {local_override}")
        return local_override
    cache_dir = Path.home() / ".cache" / "openloong" / "mediapipe"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / filename
    if target.is_file() and target.stat().st_size > 100_000:
        return target
    tmp = target.with_suffix(".part")
    print(f"首次运行：正在下载 MediaPipe 模型 {filename} -> {target} ...", file=sys.stderr, flush=True)
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(target)
    return target


def _hand_closure_from_landmarks(hand_lm) -> float:
    """由 21 个手部 3D 关键点计算四指弯曲闭合度 [0.0=张掌, 1.0=握拳]。"""
    wrist = np.array([hand_lm[0].x, hand_lm[0].y, hand_lm[0].z], dtype=float)
    ratios = []
    # 食指(5->8)、中指(9->12)、无名指(13->16)、小指(17->20) 指尖到腕距离 / 掌指关节(MCP)到腕距离
    for mcp_idx, tip_idx in ((5, 8), (9, 12), (13, 16), (17, 20)):
        mcp = np.array([hand_lm[mcp_idx].x, hand_lm[mcp_idx].y, hand_lm[mcp_idx].z], dtype=float)
        tip = np.array([hand_lm[tip_idx].x, hand_lm[tip_idx].y, hand_lm[tip_idx].z], dtype=float)
        palm_len = float(np.linalg.norm(mcp - wrist))
        if palm_len > 1e-4:
            ratios.append(float(np.linalg.norm(tip - wrist)) / palm_len)
    if not ratios:
        return 0.0
    mean_ratio = sum(ratios) / len(ratios)
    # 伸直张掌时 tip/mcp 比值约 1.85~2.1，握拳时约 0.85~1.10
    return float(np.clip((1.85 - mean_ratio) / 0.85, 0.0, 1.0))


class MediaPipePoseEstimator:
    """兼容新版 MediaPipe Tasks (0.10.21+ / 1.x, Python 3.12/3.13) 与旧版 mp.solutions 的姿态+手势估计示例。"""

    def __init__(
        self,
        *,
        pose_model: Path | None = None,
        hand_model: Path | None = None,
        max_infer_width: int = 640,
    ) -> None:
        try:
            os.environ.setdefault("GLOG_minloglevel", "2")
            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "未检测到 mediapipe，请先安装 `pip install mediapipe opencv-python`，"
                "或在 run_video_retarget.py 中接入您的自定义 3D 姿态估计模型（也可加 --demo-kinematic 进行无模型链路自检）。"
            ) from exc

        self._mp = mp
        self._max_width = max_infer_width
        self._last_ts_ms = -1
        self._use_tasks = not hasattr(mp, "solutions")

        if self._use_tasks:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            pose_asset = _ensure_cached_model(_POSE_MODEL_URL, pose_model, "pose_landmarker_lite.task")
            hand_asset = _ensure_cached_model(_HAND_MODEL_URL, hand_model, "hand_landmarker.task")
            self._pose_landmarker = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(pose_asset)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_poses=1,
                    min_pose_detection_confidence=0.35,
                    min_pose_presence_confidence=0.35,
                    min_tracking_confidence=0.35,
                )
            )
            self._hand_landmarker = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(hand_asset)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.35,
                    min_hand_presence_confidence=0.35,
                    min_tracking_confidence=0.35,
                )
            )
            # 预热一次算子图，避免首帧初始化耗时计入在线流式时钟
            dummy = np.zeros((360, 640, 3), dtype=np.uint8)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy)
            self._pose_landmarker.detect_for_video(mp_img, 0)
            self._hand_landmarker.detect_for_video(mp_img, 0)
            self._last_ts_ms = 0
        else:
            self._pose = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

    def close(self) -> None:
        if getattr(self, "_use_tasks", False):
            for attr in ("_pose_landmarker", "_hand_landmarker"):
                obj = getattr(self, attr, None)
                if obj is not None:
                    obj.close()
                    setattr(self, attr, None)
        else:
            pose = getattr(self, "_pose", None)
            if pose is not None:
                pose.close()
                self._pose = None

    def _resize_for_inference(self, rgb_frame: np.ndarray) -> np.ndarray:
        h, w = rgb_frame.shape[:2]
        if w <= self._max_width:
            return np.ascontiguousarray(rgb_frame)
        try:
            import cv2  # type: ignore

            new_h = max(1, round(h * self._max_width / w))
            return np.ascontiguousarray(cv2.resize(rgb_frame, (self._max_width, new_h), interpolation=cv2.INTER_AREA))
        except ImportError:
            step = max(1, w // self._max_width)
            return np.ascontiguousarray(rgb_frame[::step, ::step])

    def estimate(self, rgb_frame: np.ndarray, timestamp_s: float) -> HumanUpperBodyObservation | None:
        small = self._resize_for_inference(rgb_frame)
        l_closure = 0.0
        r_closure = 0.0

        if self._use_tasks:
            ts_ms = max(self._last_ts_ms + 1, round(timestamp_s * 1000.0) + 1)
            self._last_ts_ms = ts_ms
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=small)
            pose_res = self._pose_landmarker.detect_for_video(mp_img, ts_ms)
            if not pose_res.pose_world_landmarks:
                return None
            lm = pose_res.pose_world_landmarks[0]
            img_lm = pose_res.pose_landmarks[0]

            # 结合 HandLandmarker 21 关键点，按图像空间手腕距离自动关联左右手闭合度
            hand_res = self._hand_landmarker.detect_for_video(mp_img, ts_ms)
            if hand_res.hand_landmarks:
                l_wrist_2d = np.array([img_lm[15].x, img_lm[15].y], dtype=float)
                r_wrist_2d = np.array([img_lm[16].x, img_lm[16].y], dtype=float)
                for idx, h_img_lm in enumerate(hand_res.hand_landmarks):
                    h_3d = hand_res.hand_world_landmarks[idx] if idx < len(hand_res.hand_world_landmarks) else h_img_lm
                    closure = _hand_closure_from_landmarks(h_3d)
                    hw_2d = np.array([h_img_lm[0].x, h_img_lm[0].y], dtype=float)
                    if np.linalg.norm(hw_2d - l_wrist_2d) <= np.linalg.norm(hw_2d - r_wrist_2d):
                        l_closure = closure
                    else:
                        r_closure = closure
        else:
            res = self._pose.process(small)
            if not res.pose_world_landmarks:
                return None
            lm = res.pose_world_landmarks.landmark
            l_pinky_dist = math.hypot(lm[19].x - lm[15].x, lm[19].y - lm[15].y, lm[19].z - lm[15].z)
            l_closure = float(np.clip((0.09 - l_pinky_dist) / 0.05, 0.0, 1.0))

        # MediaPipe world 坐标：+X 向画面右, +Y 向下, -Z 靠近相机。
        # 当演示者正对相机时，同解剖侧转换到机器人 base_link (+X 前, +Y 左, +Z 上)：
        def to_robot_vec(a_idx: int, b_idx: int) -> np.ndarray:
            dx = lm[b_idx].x - lm[a_idx].x
            dy = lm[b_idx].y - lm[a_idx].y
            dz = lm[b_idx].z - lm[a_idx].z
            return np.array([-dz, dx, -dy], dtype=float)

        l_upper = _unit(to_robot_vec(11, 13), (0.0, 0.1, -1.0))
        l_fore = _unit(to_robot_vec(13, 15), (0.8, 0.0, -0.6))
        r_upper = _unit(to_robot_vec(12, 14), (0.0, -0.1, -1.0))
        r_fore = _unit(to_robot_vec(14, 16), (0.8, 0.0, -0.6))

        nose_x = -(lm[0].z - 0.5 * (lm[11].z + lm[12].z))
        nose_y = lm[0].x - 0.5 * (lm[11].x + lm[12].x)
        head_yaw = max(-0.5, min(0.5, math.atan2(nose_y, max(0.05, nose_x))))

        return HumanUpperBodyObservation(
            timestamp_s=timestamp_s,
            left_upper_dir=l_upper,
            left_fore_dir=l_fore,
            right_upper_dir=r_upper,
            right_fore_dir=r_fore,
            left_hand_closure=l_closure,
            right_hand_closure=r_closure,
            head_yaw_rad=head_yaw,
        )


class LingLongUpperBodyRetargeter:
    """将人体肩-肘-腕骨骼方向与手势重映射为灵龙2.0 上肢 14 轴关节角 + 手部开合角。"""

    def __init__(self, cfg: Configs | None = None) -> None:
        self.cfg = Configs.load("linglong2") if cfg is None else cfg
        self.kin = Kinematics(self.cfg)
        self.arm_slots = tuple(self.cfg.joint_index(name) for name in ARM_JOINT_NAMES)
        stand = list(self.cfg.init_pos)
        if self.cfg.teleop is not None:
            for idx, slot in enumerate(self.arm_slots):
                stand[slot] = self.cfg.teleop.stand_arm_pos[idx]
        self._stand_full = tuple(stand)
        self._q_prev = list(self._stand_full)

        # 从 URDF 自动提取灵龙2.0 左右肩关节在 base_link 下的位置与上臂/前臂几何长度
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
        targets = {
            "left_arm": (
                self._shoulder_pos["left"]
                + self._upper_len["left"] * np.asarray(obs.left_upper_dir)
                + self._fore_len["left"] * np.asarray(obs.left_fore_dir),
                obs.left_wrist_rpy,
            ),
            "right_arm": (
                self._shoulder_pos["right"]
                + self._upper_len["right"] * np.asarray(obs.right_upper_dir)
                + self._fore_len["right"] * np.asarray(obs.right_fore_dir),
                obs.right_wrist_rpy,
            ),
        }

        cur_poses = self.kin.forward(self._q_prev, chains=("left_arm", "right_arm"))
        q_full = list(self._q_prev)
        for cname, (pos, rpy) in targets.items():
            chain = self.kin.chain(cname)
            seed = self.kin.chain_positions(cname, q_full)
            nom = self.kin.chain_positions(cname, self._stand_full)
            target_pose = Pose.from_rpy(pos, rpy) if rpy is not None else Pose(pos, cur_poses[cname].quaternion)
            # 使用 solve_ik 阻尼最小二乘投影：即使人体伸展略超关节限位也取最近可行解，不会因毫米级超界抛异常中断流
            res = solve_ik(
                chain,
                target_pose,
                seed,
                position_only=(rpy is None),
                posture_target=nom,
                posture_weight=0.08,
                max_iterations=60,
                max_restarts=1,
            )
            for jname, val in zip(res.joint_names, res.q):
                q_full[self.cfg.joint_index(jname)] = float(val)

        self._q_prev = q_full
        arm_q = tuple(float(q_full[i]) for i in self.arm_slots)
        left_deg = float(np.clip(obs.left_hand_closure, 0.0, 1.0) * 90.0)
        right_deg = float(np.clip(obs.right_hand_closure, 0.0, 1.0) * 90.0)
        head_q = (float(np.clip(obs.head_yaw_rad, -0.6, 0.6)), 0.0)
        return arm_q, left_deg, right_deg, head_q


class _RealtimeTeleopStreamer:
    """50 Hz 后台持续流式发送器：解耦视觉推理帧率波动与转场空帧，防止触发运控 500 ms 超时退回 81。"""

    def __init__(self, client: TeleopClient, cfg: Configs, *, with_head: bool) -> None:
        assert cfg.teleop is not None
        self._client = client
        self._dt = 1.0 / cfg.teleop.arm_send_hz
        self._with_head = with_head
        self._lock = threading.Lock()
        self._arm_q: tuple[float, ...] = tuple(cfg.teleop.stand_arm_pos)
        self._left_deg = 0.0
        self._right_deg = 0.0
        self._head_q: tuple[float, float] | None = (0.0, 0.0) if with_head else None
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._client.check_ready()
        self._thread.start()

    def update(self, arm_q: tuple[float, ...], left_deg: float, right_deg: float, head_q: tuple[float, float]) -> None:
        with self._lock:
            self._arm_q = arm_q
            self._left_deg = left_deg
            self._right_deg = right_deg
            self._head_q = head_q if self._with_head else None
            err = self._error
        if err is not None:
            raise err

    def check_health(self) -> None:
        with self._lock:
            err = self._error
        if err is not None:
            raise err

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(2.0)
        self.check_health()

    def _loop(self) -> None:
        next_tick = time.monotonic()
        try:
            while not self._stop.is_set():
                with self._lock:
                    arm_q = self._arm_q
                    l_deg = self._left_deg
                    r_deg = self._right_deg
                    head_q = self._head_q
                self._client.send_upper_body(
                    arm_q,
                    left_gripper_deg=l_deg,
                    right_gripper_deg=r_deg,
                    head_angles=head_q,
                )
                next_tick += self._dt
                wait = next_tick - time.monotonic()
                if wait > 0:
                    if self._stop.wait(wait):
                        return
                else:
                    next_tick = time.monotonic()
        except BaseException as exc:
            with self._lock:
                self._error = exc
            self._stop.set()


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
            s = math.sin(0.5 * math.pi * min(1.0, t / 1.0))
            r_up = _unit(np.array([0.25 * s, -0.15, -1.0 + 1.65 * s]), (0.0, -0.15, -1.0))
            r_fo = _unit(np.array([0.35 * (1 - s) + 0.15 * s, -0.05, 0.85 * s - 0.5 * (1 - s)]), (0.5, 0.0, 0.5))
            obs = HumanUpperBodyObservation(
                timestamp_s=t,
                left_upper_dir=(0.0, 0.12, -0.99),
                left_fore_dir=(0.65, 0.0, -0.76),
                right_upper_dir=r_up,
                right_fore_dir=r_fo,
                left_hand_closure=0.0,
                right_hand_closure=0.0,
                head_yaw_rad=0.0,
            )
        elif t < 4.0:
            u = (t - 2.0) / 2.0
            reach = math.sin(math.pi * u)
            grasp = 1.0 if 0.35 <= u <= 0.85 else 0.0
            l_up = _unit(np.array([0.75 * reach, 0.10, -1.0 + 0.45 * reach]), (0.0, 0.1, -1.0))
            l_fo = _unit(np.array([0.85, -0.05 * reach, -0.45 + 0.55 * grasp * reach]), (0.8, 0.0, -0.5))
            obs = HumanUpperBodyObservation(
                timestamp_s=t,
                left_upper_dir=l_up,
                left_fore_dir=l_fo,
                right_upper_dir=(0.0, -0.12, -0.99),
                right_fore_dir=(0.65, 0.0, -0.76),
                left_hand_closure=grasp,
                right_hand_closure=0.0,
                head_yaw_rad=0.15 * reach,
            )
        else:
            u = (t - 4.0) / 2.0
            wave = abs(math.sin(2.0 * math.pi * u))
            r_up = _unit(np.array([0.10, -0.25 - 0.75 * wave, -0.85 + 0.85 * wave]), (0.0, -1.0, 0.0))
            r_fo = _unit(np.array([0.25 * (1 - wave), -0.95 * wave - 0.15 * (1 - wave), 0.0]), (0.0, -1.0, 0.0))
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
    parser.add_argument("--pose-model", type=Path, help="可选：本地 pose_landmarker*.task 路径（离线环境使用）")
    parser.add_argument("--hand-model", type=Path, help="可选：本地 hand_landmarker.task 路径（离线环境使用）")
    args = parser.parse_args(argv)

    cfg = Configs.load("linglong2")
    retargeter = LingLongUpperBodyRetargeter(cfg)
    frames_log: list[dict[str, object]] = []

    # 提前完成视觉模型加载与预热，避免模型下载/初始化耗时计入在线流式发送时钟
    estimator = (
        None
        if args.demo_kinematic
        else MediaPipePoseEstimator(pose_model=args.pose_model, hand_model=args.hand_model)
    )

    client = TeleopClient(args.robot_ip, configs=cfg) if args.robot_ip else None
    streamer = _RealtimeTeleopStreamer(client, cfg, with_head=args.with_head) if client is not None else None
    assert cfg.teleop is not None
    stand_arm = tuple(cfg.teleop.stand_arm_pos)

    try:
        if streamer is not None:
            streamer.start()
        wall_start: float | None = None
        source_t0: float | None = None
        last_rel_t = -1.0
        last_person_t: float | None = None

        if args.demo_kinematic:
            for obs in _demo_kinematic_observations(fps=args.fps):
                if source_t0 is None:
                    source_t0 = obs.timestamp_s
                    wall_start = time.monotonic()
                rel_t = obs.timestamp_s - source_t0
                last_rel_t = rel_t
                arm_q, l_deg, r_deg, head_q = retargeter.step(obs)
                entry = {
                    "t_s": round(obs.timestamp_s, 6),
                    "q": [round(v, 6) for v in arm_q],
                    "gripper_deg": [round(l_deg, 3), round(r_deg, 3)],
                }
                if args.with_head:
                    entry["head_q"] = [round(head_q[0], 6), round(head_q[1], 6)]
                frames_log.append(entry)
                if streamer is not None:
                    assert wall_start is not None
                    wait_s = (wall_start + rel_t) - time.monotonic()
                    if wait_s > 0:
                        time.sleep(wait_s)
                    streamer.update(arm_q, l_deg, r_deg, head_q)
        else:
            assert estimator is not None and args.video is not None
            for rgb, t_s in iter_video_rgb_frames(args.video, target_fps=args.fps):
                if source_t0 is None:
                    source_t0 = t_s
                    wall_start = time.monotonic()
                rel_t = t_s - source_t0
                if streamer is not None:
                    assert wall_start is not None
                    now_rel = time.monotonic() - wall_start
                    # 在线模式下严格对齐视频实时时钟：若上一帧推理略慢，自动跳过过期帧保证零累积滞后
                    if rel_t + (1.0 / args.fps) < now_rel:
                        streamer.check_health()
                        continue
                    wait_s = (wall_start + rel_t) - time.monotonic()
                    if wait_s > 0:
                        time.sleep(wait_s)

                obs = estimator.estimate(rgb, t_s)
                if obs is None:
                    if streamer is not None:
                        streamer.check_health()
                        # 视频转场黑场/无人物超过 0.5 s 时平滑回正至 81 预备姿态，同时保持 50 Hz 不断流
                        if last_person_t is not None and (t_s - last_person_t) > 0.5:
                            streamer.update(stand_arm, 0.0, 0.0, (0.0, 0.0))
                    continue

                last_person_t = t_s
                last_rel_t = rel_t
                arm_q, l_deg, r_deg, head_q = retargeter.step(obs)
                entry = {
                    "t_s": round(t_s, 6),
                    "q": [round(v, 6) for v in arm_q],
                    "gripper_deg": [round(l_deg, 3), round(r_deg, 3)],
                }
                if args.with_head:
                    entry["head_q"] = [round(head_q[0], 6), round(head_q[1], 6)]
                frames_log.append(entry)
                if streamer is not None:
                    streamer.update(arm_q, l_deg, r_deg, head_q)

        if streamer is not None:
            if args.hold_s > 0:
                time.sleep(args.hold_s)
            streamer.stop()
    finally:
        if streamer is not None:
            try:
                streamer.stop()
            except BaseException:
                pass
        if client is not None:
            client.close()
        if estimator is not None:
            estimator.close()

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

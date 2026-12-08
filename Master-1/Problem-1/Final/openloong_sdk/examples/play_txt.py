#!/usr/bin/env python3
"""读取双臂或整机录制 TXT 轨迹（14/16/18/31/33 列），离线校验限位或通过 Plan 301/82 (UDP 7667) 回放。"""
from __future__ import annotations

import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path
import time

import numpy as np

if __package__:
    from ._common import Configs, TeleopClient
else:
    from _common import Configs, TeleopClient

from openloong import ARM_JOINT_NAMES, HEAD_JOINT_NAMES


def load_txt_frames(
    txt_path: Path,
    *,
    frame_period_s: float = 0.01,
    timestamp_path: Path | None = None,
    use_recorded_head: bool = False,
) -> tuple[list[float], np.ndarray, np.ndarray | None, np.ndarray | None, int]:
    """Parse 14/16/18/31/33-column TXT (and optional timestamp JSON) into (times_s, arms, grippers, heads, cols)."""
    if not math.isfinite(frame_period_s) or frame_period_s <= 0:
        raise ValueError("--frame-period 必须为正数")

    arms_rows: list[tuple[float, ...]] = []
    grip_rows: list[tuple[float, float]] = []
    head_rows: list[tuple[float, float]] = []
    col_width: int | None = None

    with txt_path.open(encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, 1):
            body = raw_line.partition("#")[0].split(";", 1)[0].strip()
            if not body:
                continue
            cols = body.split()
            if len(cols) not in (14, 16, 18, 31, 33):
                raise ValueError(f"{txt_path}:{line_no}: 列数应为 14/16/18/31/33，实际为 {len(cols)}")
            if col_width is None:
                col_width = len(cols)
            elif len(cols) != col_width:
                raise ValueError(f"{txt_path}:{line_no}: 列数不一致（期望 {col_width}，实际 {len(cols)}）")
            try:
                vals = tuple(float(v) for v in cols)
            except ValueError as exc:
                raise ValueError(f"{txt_path}:{line_no}: 包含无法解析的数值") from exc
            if not all(math.isfinite(v) for v in vals):
                raise ValueError(f"{txt_path}:{line_no}: 包含非有限数值 (NaN/Inf)")

            arms_rows.append(vals[:14])
            if col_width == 16:
                grip_rows.append((vals[14], vals[15]))
            elif col_width == 18:
                head_rows.append((vals[14], vals[15]))
                grip_rows.append((vals[16], vals[17]))
            elif col_width in (31, 33):
                if use_recorded_head:
                    head_rows.append((vals[14], vals[15]))
                if col_width == 33:
                    grip_rows.append((vals[31], vals[32]))

    if not arms_rows or col_width is None:
        raise ValueError(f"{txt_path}: 未读取到有效轨迹帧")

    arms = np.asarray(arms_rows, dtype=float)
    grippers = np.asarray(grip_rows, dtype=float) if grip_rows else None
    heads = np.asarray(head_rows, dtype=float) if head_rows else None

    if timestamp_path is None:
        times_s = [i * frame_period_s for i in range(len(arms_rows))]
    else:
        meta = json.loads(timestamp_path.read_text(encoding="utf-8"))
        frames = meta.get("frames") if isinstance(meta, dict) else None
        if not isinstance(frames, list) or len(frames) != len(arms_rows):
            raise ValueError(f"{timestamp_path}: frames 数量必须与 TXT 行数一致 ({len(arms_rows)})")
        raw_t = [float(item["t_s"]) for item in frames]
        if any(not math.isfinite(t) for t in raw_t) or any(b <= a for a, b in zip(raw_t, raw_t[1:])):
            raise ValueError(f"{timestamp_path}: 时间戳 t_s 必须严格递增")
        times_s = [t - raw_t[0] for t in raw_t]
        if all("gripper_deg" in item for item in frames) and grippers is None:
            grippers = np.asarray([[float(item["gripper_deg"][0]), float(item["gripper_deg"][1])] for item in frames])
        if all("head_q" in item for item in frames) and heads is None:
            heads = np.asarray([[float(item["head_q"][0]), float(item["head_q"][1])] for item in frames])

    return times_s, arms, grippers, heads, col_width


def retime_for_speed_limit(
    times_s: list[float],
    arms: np.ndarray,
    heads: np.ndarray | None,
    max_arm_speed: float,
    max_head_speed: float,
) -> list[float]:
    """Stretch only segments whose joint velocity exceeds configured speed limits."""
    if len(times_s) <= 1:
        return list(times_s)
    dt = np.diff(times_s)
    req = np.maximum(dt, np.max(np.abs(np.diff(arms, axis=0)), axis=1) / max_arm_speed)
    if heads is not None:
        req = np.maximum(req, np.max(np.abs(np.diff(heads, axis=0)), axis=1) / max_head_speed)
    out = [0.0]
    for seg in req.tolist():
        out.append(out[-1] + seg)
    return out


def interp_row(times_s: list[float], values: np.ndarray, t: float) -> np.ndarray:
    if t <= 0.0 or len(times_s) == 1:
        return values[0]
    if t >= times_s[-1]:
        return values[-1]
    hi = bisect_right(times_s, t)
    lo = hi - 1
    w = (t - times_s[lo]) / (times_s[hi] - times_s[lo])
    return values[lo] + w * (values[hi] - values[lo])


def validate_bounds(
    cfg: Configs,
    arms: np.ndarray,
    grippers: np.ndarray | None,
    heads: np.ndarray | None,
    *,
    clamp: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    arm_slots = [cfg.joint_index(name) for name in ARM_JOINT_NAMES]
    arm_lo = np.array([max(-3.14, cfg.limits.q_lower[i]) for i in arm_slots], dtype=float)
    arm_hi = np.array([min(3.14, cfg.limits.q_upper[i]) for i in arm_slots], dtype=float)
    if clamp:
        arms = np.clip(arms, arm_lo, arm_hi)
    else:
        bad = np.argwhere((arms < arm_lo) | (arms > arm_hi))
        if bad.size:
            r, j = int(bad[0, 0]), int(bad[0, 1])
            raise ValueError(
                f"第 {r + 1} 帧 {ARM_JOINT_NAMES[j]}={arms[r, j]:g} rad 超出限位 [{arm_lo[j]:g}, {arm_hi[j]:g}]"
            )

    if grippers is not None:
        if clamp:
            grippers = np.clip(grippers, 0.0, 90.0)
        elif np.any((grippers < 0.0) | (grippers > 90.0)):
            raise ValueError("TXT 手部闭合角必须在 [0, 90] 度范围内")

    if heads is not None:
        teleop = cfg.teleop
        head_slots = [cfg.joint_index(name) for name in HEAD_JOINT_NAMES]
        h_lo = np.array(teleop.head_q_lower if teleop else [cfg.limits.q_lower[i] for i in head_slots], dtype=float)
        h_hi = np.array(teleop.head_q_upper if teleop else [cfg.limits.q_upper[i] for i in head_slots], dtype=float)
        if clamp:
            heads = np.clip(heads, h_lo, h_hi)
        else:
            bad_h = np.argwhere((heads < h_lo) | (heads > h_hi))
            if bad_h.size:
                r, j = int(bad_h[0, 0]), int(bad_h[0, 1])
                raise ValueError(
                    f"第 {r + 1} 帧 {HEAD_JOINT_NAMES[j]}={heads[r, j]:g} rad 超出限位 [{h_lo[j]:g}, {h_hi[j]:g}]"
                )
    return arms, grippers, heads


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("txt", type=Path, help="TXT 轨迹文件路径（支持 14/16/18/31/33 列）")
    parser.add_argument("--timestamps", type=Path, help="可选：含 frames[].t_s 的 JSON 时间戳文件")
    parser.add_argument("--frame-period", type=float, default=0.01, help="无 JSON 时的 TXT 帧周期（秒），默认 0.01")
    parser.add_argument("--robot-ip", help="目标仿真或实机 IP（需已进入 Plan 301/82）；省略则仅做离线校验")
    parser.add_argument("--port", type=int, help="可选：自定义 UDP 反馈端口（默认 8006）")
    parser.add_argument("--command-port", type=int, help="可选：自定义 UDP 控制端口（默认 7667）")
    parser.add_argument("--gripper-deg", type=float, nargs=2, default=(0.0, 0.0), metavar=("LEFT", "RIGHT"),
                        help="当 TXT 未包含手部列时使用的左右手角度（0~90 度），默认 0 0")
    parser.add_argument("--use-head", action="store_true", help="对 31/33 列整机 TXT 同时提取第 15、16 列头部角")
    parser.add_argument("--clamp", action="store_true", help="将超出 URDF 限位的角度裁剪至边界而非报错")
    parser.add_argument("--max-speed", type=float, help="双臂最大角速度上限 (rad/s)，默认读取 param.json (0.8)")
    parser.add_argument("--send-hz", type=float, help="发送频率 (Hz)，默认读取 param.json (50.0)")
    parser.add_argument("--hold-s", type=float, default=0.5, help="播放结束后继续维持末帧的秒数，默认 0.5")
    args = parser.parse_args(argv)

    if not all(0.0 <= g <= 90.0 for g in args.gripper_deg):
        parser.error("--gripper-deg 必须在 [0, 90] 度范围内")

    try:
        cfg = Configs.load("linglong2")
        teleop = cfg.teleop
        assert teleop is not None
        max_speed = args.max_speed if args.max_speed is not None else teleop.arm_max_speed_rad_s
        send_hz = args.send_hz if args.send_hz is not None else teleop.arm_send_hz
        if max_speed <= 0 or send_hz <= 0 or args.hold_s < 0:
            raise ValueError("速度、频率必须为正数，--hold-s 不能为负数")

        raw_times, arms, grippers, heads, cols = load_txt_frames(
            args.txt,
            frame_period_s=args.frame_period,
            timestamp_path=args.timestamps,
            use_recorded_head=args.use_head,
        )
        arms, grippers, heads = validate_bounds(cfg, arms, grippers, heads, clamp=args.clamp)
        planned_times = retime_for_speed_limit(raw_times, arms, heads, max_speed, teleop.head_max_speed_rad_s)
        duration_s = planned_times[-1]

        summary = {
            "mode": "play" if args.robot_ip else "offline",
            "columns": cols,
            "frames": int(arms.shape[0]),
            "source_duration_s": round(raw_times[-1], 4),
            "playback_duration_s": round(duration_s, 4),
            "embedded_grippers": grippers is not None,
            "embedded_head": heads is not None,
        }
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        if not args.robot_ip:
            return 0

        arm_slots = [cfg.joint_index(name) for name in ARM_JOINT_NAMES]
        dt = 1.0 / send_hz
        with TeleopClient(
            args.robot_ip,
            port=args.port,
            command_port=args.command_port,
            configs=cfg,
            max_speed_rad_s=max_speed,
        ) as client:
            initial = client.check_ready()
            measured = np.array([initial.q[i] for i in arm_slots], dtype=float)
            lead_in_delta = float(np.max(np.abs(arms[0] - measured)))
            lead_in_wait_s = max(0.4, 1.875 * lead_in_delta / max_speed) if lead_in_delta > 1e-4 else 0.0
            if heads is not None:
                head_d0 = float(np.max(np.abs(heads[0])))
                if head_d0 > 1e-4:
                    lead_in_wait_s = max(lead_in_wait_s, 2.0 * dt + head_d0 / teleop.head_max_speed_rad_s)

            # 阶段 A：平滑导入首帧姿态（由 TeleopClient 内部执行五次多项式 C^2 导入与头部零位锚定）
            if lead_in_wait_s > 0.0:
                lead_steps = max(1, math.ceil(lead_in_wait_s * send_hz))
                t0 = time.monotonic()
                g0 = grippers[0] if grippers is not None else args.gripper_deg
                h0 = tuple(heads[0].tolist()) if heads is not None else None
                for k in range(lead_steps):
                    client.send_upper_body(
                        arms[0].tolist(),
                        left_gripper_deg=float(g0[0]),
                        right_gripper_deg=float(g0[1]),
                        head_angles=h0,
                    )
                    sleep_s = (t0 + (k + 1) * dt) - time.monotonic()
                    if sleep_s > 0:
                        time.sleep(sleep_s)

            # 阶段 B：按限速重定时后的时间轴实时插值下发
            play_t0 = time.monotonic()
            step = 0
            while True:
                elapsed = min(duration_s, step * dt)
                q_row = interp_row(planned_times, arms, elapsed)
                g_row = interp_row(planned_times, grippers, elapsed) if grippers is not None else args.gripper_deg
                h_row = tuple(interp_row(planned_times, heads, elapsed).tolist()) if heads is not None else None
                report = client.send_upper_body(
                    q_row.tolist(),
                    left_gripper_deg=float(g_row[0]),
                    right_gripper_deg=float(g_row[1]),
                    head_angles=h_row,
                )
                if step % max(1, round(send_hz / 2)) == 0 or elapsed >= duration_s:
                    print(json.dumps({
                        "traj_s": round(elapsed, 3),
                        "gripper_deg": report["gripper_deg"],
                        "head_q": report["head_q"],
                    }, ensure_ascii=False), flush=True)
                if elapsed >= duration_s:
                    break
                step += 1
                sleep_s = (play_t0 + step * dt) - time.monotonic()
                if sleep_s > 0:
                    time.sleep(sleep_s)

            # 阶段 C：维持末帧姿态
            client.hold(args.hold_s)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

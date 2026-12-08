#!/usr/bin/env python3
"""使用 TeleopClient 向 Plan 301/82 (UDP 7667) 实时流式发送上肢 + 灵巧手 + 头部重映射指令。"""
from __future__ import annotations

import argparse
import json
import math
import time

if __package__:
    from ._common import Configs, TeleopClient
else:
    from _common import Configs, TeleopClient

from openloong import ARM_JOINT_NAMES, Kinematics, Pose


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true", help="离线运行双臂 IK 与手部/头部帧生成预演")
    mode.add_argument("--robot-ip", help="已进入 Plan 301 且开启 82 模式的仿真或实机 IP")
    parser.add_argument("--port", type=int, help="可选：自定义 UDP 反馈端口（默认 8006）")
    parser.add_argument("--command-port", type=int, help="可选：自定义 UDP 控制端口（默认 7667）")
    parser.add_argument("--duration-s", type=float, default=3.0, help="流式演示时长（秒），默认 3.0")
    parser.add_argument("--hz", type=float, default=50.0, help="发送频率（Hz），默认 50.0")
    parser.add_argument("--with-head", action="store_true", help="同时流式发送头部 yaw/pitch 角度")
    parser.add_argument("--hold-s", type=float, default=0.5, help="结束后继续按发送频率维持末帧秒数，默认 0.5")
    args = parser.parse_args(argv)
    if args.duration_s <= 0 or args.hz <= 0 or args.hold_s < 0:
        parser.error("--duration-s 与 --hz 必须为正数，--hold-s 不能为负数")

    cfg = Configs.load("linglong2")
    teleop = cfg.teleop
    assert teleop is not None
    kin = Kinematics(cfg)
    arm_slots = tuple(cfg.joint_index(name) for name in ARM_JOINT_NAMES)
    stand_full = list(cfg.init_pos)
    for idx, slot in enumerate(arm_slots):
        stand_full[slot] = teleop.stand_arm_pos[idx]
    posture_ref = tuple(stand_full)
    q_seed = list(posture_ref)
    base_poses = kin.forward(q_seed, chains=("left_arm", "right_arm"))
    dt = 1.0 / args.hz
    steps = max(1, round(args.duration_s * args.hz))

    def compute_retarget_step(t: float):
        phase = math.sin(2.0 * math.pi * t / args.duration_s)
        left_pos = (
            base_poses["left_arm"].position[0] + 0.08 * max(0.0, phase),
            base_poses["left_arm"].position[1] - 0.03 * max(0.0, phase),
            base_poses["left_arm"].position[2] + 0.04 * max(0.0, phase),
        )
        right_pos = (
            base_poses["right_arm"].position[0] + 0.04 * max(0.0, -phase),
            base_poses["right_arm"].position[1] - 0.05 * max(0.0, -phase),
            base_poses["right_arm"].position[2] + 0.06 * max(0.0, -phase),
        )
        nonlocal q_seed
        solved = kin.inverse(
            q_seed,
            {
                "left_arm": Pose(left_pos, base_poses["left_arm"].quaternion),
                "right_arm": Pose(right_pos, base_poses["right_arm"].quaternion),
            },
            position_only=("left_arm", "right_arm"),
            posture_target=posture_ref,
            posture_weight=0.05,
        )
        q_seed = list(solved)
        arm_q = tuple(solved[i] for i in arm_slots)
        left_grip = 70.0 * max(0.0, phase)
        right_grip = 0.0
        head_q = (0.25 * phase, 0.0) if args.with_head else None
        return arm_q, left_grip, right_grip, head_q

    if args.offline:
        first = compute_retarget_step(0.0)
        mid = compute_retarget_step(0.25 * args.duration_s)
        print(json.dumps({
            "mode": "offline",
            "steps": steps,
            "hz": args.hz,
            "sample_mid_arm_q": [round(v, 4) for v in mid[0]],
            "sample_mid_gripper_deg": [round(mid[1], 2), round(mid[2], 2)],
            "sample_mid_head_q": list(mid[3]) if mid[3] is not None else None,
            "first_arm_q_len": len(first[0]),
        }, ensure_ascii=False))
        return 0

    try:
        with TeleopClient(args.robot_ip, port=args.port, command_port=args.command_port, configs=cfg) as client:
            t0 = time.monotonic()
            for step in range(steps):
                t = step * dt
                arm_q, left_grip, right_grip, head_q = compute_retarget_step(t)
                report = client.send_upper_body(
                    arm_q,
                    left_gripper_deg=left_grip,
                    right_gripper_deg=right_grip,
                    head_angles=head_q,
                )
                if step % max(1, round(args.hz / 5)) == 0:
                    print(json.dumps(report, ensure_ascii=False), flush=True)
                sleep_s = (t0 + (step + 1) * dt) - time.monotonic()
                if sleep_s > 0:
                    time.sleep(sleep_s)
            client.hold(args.hold_s)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

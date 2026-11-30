#!/usr/bin/env python3
"""Validate a TXT trajectory offline or play it through stock Plan 301/82."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.source_import import load_source_package

load_source_package(ROOT)
from openloong.control import ArmTargetClient, JntSdkClient
from openloong.trajectory import ARM_TXT_FRAME_PERIOD_S, play_arm_trajectory, prepare_arm_trajectory


def play(trajectory, arm_ids, settings, feedback, arms, gripper_deg):
    def print_sample(sample):
        print(json.dumps(sample), flush=True)

    play_arm_trajectory(trajectory, arm_ids, settings, feedback, arms, gripper_deg,
                        on_sample=print_sample)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--frame-period", type=float, default=ARM_TXT_FRAME_PERIOD_S,
                        help="TXT row period in seconds")
    parser.add_argument("--timestamps", type=Path, help="retarget JSON with original video timestamps")
    parser.add_argument("--robot-ip", help="send to a robot already in 301/82, omit for offline validation")
    parser.add_argument("--gripper-deg", type=float, nargs=2, metavar=("LEFT", "RIGHT"),
                        help="fixed 0–90 degree gripper targets required by native 82 when sending")
    args = parser.parse_args()
    if args.robot_ip and (args.gripper_deg is None or not all(0 <= q <= 90 for q in args.gripper_deg)):
        parser.error("--robot-ip requires --gripper-deg LEFT RIGHT (0–90 degrees)")
    try:
        source, planned, arm_ids, settings = prepare_arm_trajectory(
            args.trajectory, frame_period_s=args.frame_period, timestamp_path=args.timestamps,
        )
        print(json.dumps({
            "mode": "play" if args.robot_ip else "offline",
            "frames": len(source.times_s), "source_start_s": source.source_start_s,
            "source_duration_s": source.duration_s, "playback_duration_s": planned.duration_s,
        }), flush=True)
        if args.robot_ip:
            with JntSdkClient(args.robot_ip) as feedback, ArmTargetClient(args.robot_ip) as arms:
                play(planned, arm_ids, settings, feedback, arms, args.gripper_deg)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Export a fixed-stance single-arm reach as a standard 14-axis TXT."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.source_import import load_source_package

load_source_package(ROOT)
from openloong import JntSdkClient, load_model_layout
from openloong.trajectory import (
    ARM_TXT_FRAME_PERIOD_S, ARM_TXT_MOVING_ARM_PREFIX, arm_feedback_indices,
    plan_single_arm_trajectory,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("left", "right"), required=True)
    parser.add_argument("--position", type=float, nargs=3, metavar=("X", "Y", "Z"), required=True,
                        help="TCP target in base_link metres")
    parser.add_argument("--quaternion", type=float, nargs=4, metavar=("W", "X", "Y", "Z"),
                        help="optional final TCP orientation in base_link")
    parser.add_argument("--tcp-xyz", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                        help="TCP offset in wrist-link metres")
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--start-q", type=float, nargs=14, metavar="RAD",
                       help="measured or simulated arm angles, left arm first")
    start.add_argument("--robot-ip", help="read starting angles via UDP 8006")
    parser.add_argument("--output", type=Path, required=True, help="output TXT path")
    args = parser.parse_args()

    try:
        layout = load_model_layout("linglong_l_v2")
        start_q = args.start_q
        if args.robot_ip:
            with JntSdkClient(args.robot_ip) as feedback:
                q = feedback.read_state().q
            start_q = tuple(q[i] for i in arm_feedback_indices(layout))
        trajectory = plan_single_arm_trajectory(
            args.arm, args.position, start_q,
            orientation_wxyz=args.quaternion, tcp_xyz=args.tcp_xyz, layout=layout,
        )
        np.savetxt(args.output, trajectory.positions_rad, fmt="%.17g",
                   header=f"{ARM_TXT_MOVING_ARM_PREFIX}{args.arm}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({
        "output": str(args.output),
        "arm": args.arm,
        "frames": len(trajectory.times_s),
        "frame_period_s": ARM_TXT_FRAME_PERIOD_S,
        "duration_s": trajectory.duration_s,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

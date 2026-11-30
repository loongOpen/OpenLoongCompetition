#!/usr/bin/python3
"""Compute URDF TCP FK or bounded IK offline; never connect to a robot."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.source_import import load_source_package

load_source_package(ROOT)
from openloong.kinematics import KinematicChain, KinematicsError, Pose


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--base-link", required=True)
    parser.add_argument("--end-link", required=True)
    parser.add_argument("--seed", type=float, nargs="+", required=True,
                        help="all movable chain joints in base-to-end order; rad or m")
    parser.add_argument("--position", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="TCP target in base-link metres; omit to print seed FK")
    orientation = parser.add_mutually_exclusive_group()
    orientation.add_argument("--rpy", type=float, nargs=3, metavar=("ROLL", "PITCH", "YAW"),
                             help="target radians, Rz(yaw) Ry(pitch) Rx(roll)")
    orientation.add_argument("--quaternion", type=float, nargs=4,
                             metavar=("W", "X", "Y", "Z"), help="target quaternion wxyz")
    parser.add_argument("--position-only", action="store_true",
                        help="optimize position; still report orientation error")
    parser.add_argument("--active-joints", nargs="+",
                        help="movable chain joint names that IK may change")
    parser.add_argument("--tcp-xyz", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                        metavar=("X", "Y", "Z"), help="end-link-local TCP offset in metres")
    parser.add_argument("--tcp-rpy", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                        metavar=("ROLL", "PITCH", "YAW"), help="end-link-local TCP rotation in radians")
    parser.add_argument("--max-iterations", type=int, default=200)
    args = parser.parse_args()
    if args.max_iterations < 1:
        parser.error("--max-iterations must be a positive integer")
    if args.position is None and (args.rpy is not None or args.quaternion is not None or args.position_only):
        parser.error("--rpy, --quaternion and --position-only require --position")

    try:
        chain = KinematicChain.from_urdf(
            args.urdf.expanduser().resolve(), base_link=args.base_link, end_link=args.end_link,
            active_joints=args.active_joints, tcp_xyz=args.tcp_xyz, tcp_rpy=args.tcp_rpy,
        )
        initial_pose = chain.forward(args.seed)
        if args.position is None:
            print(json.dumps(asdict(initial_pose), allow_nan=False))
            return 0
        target = (Pose.from_rpy(args.position, args.rpy) if args.rpy is not None else
                  Pose(args.position, args.quaternion if args.quaternion is not None else initial_pose.quaternion))
        result = chain.inverse(target, args.seed, position_only=args.position_only,
                               max_iterations=args.max_iterations)
        print(json.dumps(asdict(result), allow_nan=False))
        return 0 if result.converged else 1
    except (KinematicsError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())

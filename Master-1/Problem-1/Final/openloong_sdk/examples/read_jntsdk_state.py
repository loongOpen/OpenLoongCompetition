#!/usr/bin/env python3
"""Read stock jntSdk joint and IMU feedback over UDP 8006."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.source_import import load_source_package

load_source_package(ROOT)
from openloong.control import JntSdkClient


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-ip", required=True)
    parser.add_argument("--samples", type=int, default=1, help="number of samples at 10 Hz")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    try:
        with JntSdkClient(args.robot_ip) as robot:
            for index in range(args.samples):
                if index:
                    time.sleep(0.1)
                print(json.dumps(asdict(robot.read_state()), ensure_ascii=False), flush=True)
    except OSError as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

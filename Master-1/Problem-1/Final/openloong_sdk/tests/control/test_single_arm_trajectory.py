import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from openloong import KinematicChain, load_model_layout
from openloong.trajectory import plan_single_arm_trajectory, prepare_arm_trajectory


ROOT = Path(__file__).resolve().parents[2]
START_Q = (0.0, 0.2, 0.0, 1.15, 0.0, 0.0, 0.0, 0.0, -0.2, 0.0, 1.15, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("side,active,held,target", [
    ("left", slice(0, 7), slice(7, 14), (0.15, 0.31, -0.15)),
    ("right", slice(7, 14), slice(0, 7), (0.15, -0.31, -0.15)),
])
def test_single_arm_reaches_target_and_holds_other_arm(side, active, held, target):
    layout = load_model_layout("linglong_l_v2")
    chain = KinematicChain.from_urdf(layout.urdf_path, base_link="base_link",
                                     end_link=f"{side}_wrist_yaw_link")
    plan = plan_single_arm_trajectory(side, target, START_Q)
    positions = np.array(plan.positions_rad)

    assert plan.moving_arm == side
    assert plan.positions_rad[0] == START_Q
    assert np.all(positions[:, held] == START_Q[held])
    np.testing.assert_allclose(chain.forward(positions[-1, active]).position, target, atol=1e-4, rtol=0)
    speed = np.abs(np.diff(positions, axis=0)) / np.diff(plan.times_s)[:, None]
    assert speed.max() <= layout.control["arm_max_speed_rad_s"]


def test_single_arm_ik_uses_native_limits_before_solving():
    layout = load_model_layout("linglong_l_v2")
    chain = KinematicChain.from_urdf(layout.urdf_path, base_link="base_link",
                                     end_link="left_wrist_yaw_link")
    seed = (-0.2, 3.05, 0.035, 1.216, 0.261, 0.067, 0.204)
    legal_goal = (0.027, 3.096, 0.253, 0.567, -0.128, -0.188, -0.256)
    target = chain.forward(legal_goal).position

    plan = plan_single_arm_trajectory("left", target, seed + START_Q[7:])

    assert np.max(np.abs(plan.positions_rad)) <= 3.14
    np.testing.assert_allclose(chain.forward(plan.positions_rad[-1][:7]).position, target, atol=1e-4, rtol=0)


def test_single_arm_cli_exports_a_replayable_txt(tmp_path):
    path = tmp_path / "reach.txt"
    command = [
        sys.executable, str(ROOT / "examples" / "plan_arm.py"),
        "--arm", "left", "--position", "0.15", "0.31", "-0.15",
        "--start-q", *(str(q) for q in START_Q), "--output", str(path),
    ]
    subprocess.run(command, check=True, capture_output=True)
    assert path.read_text(encoding="utf-8").splitlines()[0] == "# openloong_moving_arm=left"
    source, planned, *_ = prepare_arm_trajectory(path)
    assert source.moving_arm == "left"
    assert source.positions_rad[0] == START_Q
    assert planned is source

    command[5] = "2.0"
    path.unlink()
    failed = subprocess.run(command, capture_output=True, text=True)
    assert failed.returncode == 1
    assert "IK did not converge" in failed.stderr
    assert not path.exists()

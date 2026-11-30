"""Exercise the two stock protocols without a robot or bridge."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import replace
from pathlib import Path
import json
import socket
import struct
import subprocess
import sys
from threading import Event
from types import SimpleNamespace

import pytest

import openloong.trajectory as motion
from openloong.config import load_model_layout
from openloong.control import ArmTargetClient, JntSdkClient
from openloong.control.receive import decode_jntsdk_state
from openloong.control.mocap import decode_mocap_frame
from openloong.kinematics import KinematicChain
from openloong.trajectory import (
    ArmTrajectory, load_arm_trajectory, play_arm_trajectory, prepare_arm_trajectory,
)


ROOT = Path(__file__).resolve().parents[2]


def feedback_packet(timestamp=12.5):
    joints = tuple(i / 16 for i in range(31))
    return b"".join((
        struct.pack("<id2h16s2h4f", 1114, timestamp, 82, 301, b"teleop_wbc", 1, 2, 0, 0, 0, 0),
        struct.pack("<9f", 0.125, 0.25, -0.5, 1, 2, 3, 4, 5, 9.75),
        struct.pack("<93f", *joints, *(-q for q in joints), *joints),
        struct.pack("<93h", *range(31), *range(31), *range(31)),
        struct.pack("<93f", *(0,) * 93),
        struct.pack("<24f", *range(24)),
    ))


def test_old_arm82_client_name_is_removed():
    import openloong
    import openloong.control as control

    assert not hasattr(openloong, "Arm82Client")
    assert not hasattr(control, "Arm82Client")
    assert not hasattr(motion, "prepare_arm82_trajectory")
    assert hasattr(motion, "prepare_arm_trajectory")


def test_jntsdk_feedback_layout():
    state = decode_jntsdk_state(feedback_packet())
    assert (state.operator_key, state.plan_key, state.plan_name) == (82, 301, "teleop_wbc")
    assert state.q == tuple(i / 16 for i in range(31))
    assert state.dq[30] == -30 / 16
    assert state.imu.rpy == (0.125, 0.25, -0.5)
    assert state.imu.gyro == (1, 2, 3)
    assert state.imu.acc == (4, 5, 9.75)
    assert state.driver_error[30] == 30
    assert state.target_right_fingers == tuple(range(18, 24))
    for invalid in (feedback_packet()[:-1], b"\0" * 1114, feedback_packet() + b"!"):
        with pytest.raises(ValueError):
            decode_jntsdk_state(invalid)


def test_udp_loopback():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as state_peer, \
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as arm_peer:
        for peer in (state_peer, arm_peer):
            peer.bind(("127.0.0.1", 0))
            peer.settimeout(2)
        with JntSdkClient(*state_peer.getsockname(), timeout=2) as feedback, \
                ArmTargetClient(*arm_peer.getsockname()) as arms, ThreadPoolExecutor(1) as pool:
            result = pool.submit(feedback.read_state)
            probe, sender = state_peer.recvfrom(2048)
            assert probe == b"\0" * 4
            state_peer.sendto(b"invalid", sender)
            state_peer.sendto(feedback_packet(), sender)
            state = result.result(timeout=3)
            assert state.plan_key == 301 and state.received_monotonic_ns > 0

            # After a pause a released peer can leave older, valid frames queued.
            stale = bytearray(feedback_packet(timestamp=13.5))
            struct.pack_into("<h", stale, 12, 81)
            state_peer.sendto(stale, sender)
            resumed = pool.submit(feedback.read_state)
            with pytest.raises(FutureTimeout):
                resumed.result(timeout=0.05)
            state_peer.sendto(feedback_packet(timestamp=14.5), sender)
            assert resumed.result(timeout=3).operator_key == 82

            for index, hold in enumerate((False, True)):
                arms.send(state.q[:14], left_gripper_deg=10, right_gripper_deg=20, hold_after=hold)
                payload, source = arm_peer.recvfrom(512)
                frame = decode_mocap_frame(payload)
                assert frame.index == index
                assert frame.tracking_phase == (0x4C4C3832 if hold else 0)
                assert (arms.local_port, arms.last_frame_index) == (source[1], index)
                assert frame.joint_pos == (0.0,) * 12 + state.q[:14]
                assert (frame.left_gripper_deg, frame.right_gripper_deg) == (10, 20)
                assert frame.left_hand == frame.right_hand == ()


def test_arm_trajectory_preserves_targets_and_retimes_only_fast_segments(tmp_path):
    names = [f"joint{i}" for i in range(14)]
    rows = [[0.0] * 14, [0.0] * 13 + [0.25], [0.0] * 13 + [0.5]]
    txt = tmp_path / "arms.txt"
    txt.write_text("\n".join(" ".join(map(str, q)) for q in rows))
    pts = tmp_path / "arms.json"
    pts.write_text(json.dumps({"joint_names": names[::-1], "frames": [
        {"t_s": t, "q": q} for t, q in zip((2, 2.125, 3.125), rows)
    ]}))
    trajectory = load_arm_trajectory(txt, timestamp_path=pts, joint_names=names)
    assert trajectory.source_start_s == 2
    assert trajectory.times_s == (0.0, 0.125, 1.125)
    assert trajectory.positions_rad[-1][0] == 0.5
    limited = trajectory.with_speed_limit(0.5)
    assert limited.times_s == (0.0, 0.5, 1.5)
    assert limited.positions_rad == trajectory.positions_rad
    assert limited.sample(0.25)[0] == 0.125
    with pytest.raises(ValueError, match="arm axis 1"):
        trajectory.validate([-1] * 14, [0.3] * 14)


@pytest.fixture
def sample_arm_motion(tmp_path):
    path = tmp_path / "arms.txt"
    initial = (0.0,) * 14
    target = (0.1, *(0.0,) * 6, -0.1, *(0.0,) * 6)
    path.write_text("\n".join(" ".join(map(str, pose)) for pose in (initial, target)) + "\n", encoding="utf-8")
    return path


def test_prepare_arm_trajectory_uses_urdf_limits(sample_arm_motion):
    layout = load_model_layout("linglong_l_v2")
    source, planned, arm_ids, settings = prepare_arm_trajectory(sample_arm_motion)
    assert arm_ids == tuple(range(14))
    assert settings["limits_source"] == "urdf"
    assert settings["max_speed_rad_s"] == 0.8
    assert settings["send_hz"] == 50.0
    expected_lower, expected_upper = [], []
    for side in ("left", "right"):
        group = layout.groups[f"{side}_arm"]
        chain = KinematicChain.from_urdf(
            layout.urdf_path, base_link="base_link",
            end_link=f"{side}_wrist_yaw_link", active_joints=group,
        )
        index = {name: position for position, name in enumerate(chain.joint_names)}
        expected_lower.extend(chain.lower_limits[index[name]] for name in group)
        expected_upper.extend(chain.upper_limits[index[name]] for name in group)
    assert settings["lower_rad"] == pytest.approx(expected_lower)
    assert settings["upper_rad"] == pytest.approx(expected_upper)
    assert len(source.positions_rad) == len(planned.positions_rad)


def test_play_arms_defaults_to_offline(sample_arm_motion):
    result = subprocess.run(
        [sys.executable, "-I", str(ROOT / "examples/play_arms.py"), str(sample_arm_motion)],
        check=True, capture_output=True, text=True, timeout=10,
    )
    report = json.loads(result.stdout)
    assert report["mode"] == "offline"
    assert report["frames"] == 2
    assert report["playback_duration_s"] > report["source_duration_s"]


def test_player_approaches_from_feedback_and_ends_at_last_target(monkeypatch):
    now = 0.0

    def sleep(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(motion, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    state = replace(decode_jntsdk_state(feedback_packet()), q=(0.0,) * 31, driver_error=(0,) * 31)
    targets = []
    arms = SimpleNamespace(send=lambda q, **gripper: targets.append(q))
    feedback = SimpleNamespace(read_state=lambda: state)
    trajectory = ArmTrajectory((0.0, 0.2), ((0.2,) * 14, (0.4,) * 14))
    settings = {"lower_rad": [-1] * 14, "upper_rad": [1] * 14, "max_speed_rad_s": 1, "send_hz": 10}

    samples = []
    play_arm_trajectory(trajectory, range(14), settings, feedback, arms, (0, 0),
                        on_sample=samples.append)

    assert [sample["target_q"] for sample in samples] == targets
    assert samples[-1]["actual_q"] == [0.0] * 14
    assert [q[0] for q in targets] == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4])


def test_player_cancels_while_waiting_for_feedback():
    stop = Event()
    state = replace(decode_jntsdk_state(feedback_packet()), q=(0.0,) * 31, driver_error=(0,) * 31)
    reads = 0

    def read_state():
        nonlocal reads
        reads += 1
        if reads == 2:
            stop.set()
        return state

    targets, samples = [], []
    arms = SimpleNamespace(send=lambda q, **gripper: targets.append(q))
    feedback = SimpleNamespace(read_state=read_state)
    trajectory = ArmTrajectory((0.0, 0.2), ((0.0,) * 14, (0.2,) * 14))
    settings = {"lower_rad": [-1] * 14, "upper_rad": [1] * 14, "max_speed_rad_s": 1, "send_hz": 50}
    play_arm_trajectory(trajectory, range(14), settings, feedback, arms, (0, 0),
                        on_sample=samples.append, stop=stop)

    assert reads == 2
    assert targets == [(0.0,) * 14]
    assert len(samples) == 1

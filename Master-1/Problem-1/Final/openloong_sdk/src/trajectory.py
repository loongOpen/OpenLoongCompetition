"""Plan, prepare and stream 14-axis TXT arm trajectories."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
import json
import math
from numbers import Integral
import time
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Callable, Mapping, Sequence

import numpy as np

from .config import ModelLayout, load_model_layout
from .kinematics import KinematicChain, Pose

if TYPE_CHECKING:
    from .control.send import ArmTargetClient
    from .control.receive import JntSdkClient, JntSdkState


_ARM_AXES = 14
_ARM_SLICES = {"left": slice(0, 7), "right": slice(7, 14)}
_ARM_MAX_SPEED_RAD_S = 0.8
ARM_TXT_FRAME_PERIOD_S = 0.01
ARM_TXT_MOVING_ARM_PREFIX = "openloong_moving_arm="


def _position_limits(lower_rad: Sequence[float], upper_rad: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    lower = np.maximum(lower_rad, -3.14)
    upper = np.minimum(upper_rad, 3.14)
    if (lower.shape != (_ARM_AXES,) or upper.shape != (_ARM_AXES,)
            or not np.all(lower <= upper)):
        raise ValueError("expected 14 ordered arm position limits inside the native range")
    return lower, upper


def _check_positions(positions: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> None:
    outside = np.argwhere((positions < lower) | (positions > upper))
    if outside.size:
        row, joint = outside[0]
        raise ValueError(f"frame {row + 1}, arm axis {joint + 1}: {positions[row, joint]:g} rad "
                         f"outside [{lower[joint]:g}, {upper[joint]:g}] rad")


def _limit_start_pose(measured: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    # Feedback is float32. Accept the wire representation of a joint on its limit.
    _check_positions(measured[None, :], np.minimum(lower, lower.astype(np.float32)),
                     np.maximum(upper, upper.astype(np.float32)))
    return np.clip(measured, lower, upper)


@dataclass(frozen=True)
class ArmTrajectory:
    """Targets in radians and times in seconds relative to the first frame."""

    times_s: tuple[float, ...]
    positions_rad: tuple[tuple[float, ...], ...]
    source_start_s: float = 0.0
    moving_arm: str | None = None

    def __post_init__(self) -> None:
        if self.moving_arm is not None and self.moving_arm not in _ARM_SLICES:
            raise ValueError("moving arm must be left or right")
        times = np.asarray(self.times_s)
        positions = np.asarray(self.positions_rad)
        if times.dtype.kind not in "fiu" or positions.dtype.kind not in "fiu":
            raise ValueError("trajectory timestamps and positions must be real numbers")
        times = times.astype(float, copy=False)
        positions = positions.astype(float, copy=False)
        if (times.ndim != 1 or not times.size or times[0] != 0.0
                or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0.0)):
            raise ValueError("trajectory timestamps must be finite, start at zero and strictly increase")
        if positions.shape != (times.size, _ARM_AXES) or not np.all(np.isfinite(positions)):
            raise ValueError("trajectory must have 14 finite joint positions per timestamp")
        object.__setattr__(self, "times_s", tuple(times.tolist()))
        object.__setattr__(self, "positions_rad", tuple(map(tuple, positions.tolist())))

    @property
    def duration_s(self) -> float:
        return self.times_s[-1]

    def sample(self, elapsed_s: float) -> tuple[float, ...]:
        if elapsed_s <= 0:
            return self.positions_rad[0]
        if elapsed_s >= self.duration_s:
            return self.positions_rad[-1]
        right = bisect_right(self.times_s, elapsed_s)
        left = right - 1
        weight = (elapsed_s - self.times_s[left]) / (self.times_s[right] - self.times_s[left])
        return tuple(a + (b - a) * weight for a, b in zip(self.positions_rad[left], self.positions_rad[right]))

    def validate(self, lower_rad: Sequence[float], upper_rad: Sequence[float]) -> None:
        """Reject targets outside the configured limits or the native 82 angle range."""
        _check_positions(np.asarray(self.positions_rad), *_position_limits(lower_rad, upper_rad))

    def with_speed_limit(self, max_speed_rad_s: float) -> ArmTrajectory:
        """Lengthen fast segments without changing positions or shortening others."""
        if not math.isfinite(max_speed_rad_s) or max_speed_rad_s <= 0:
            raise ValueError("maximum joint speed must be positive")
        duration = np.diff(self.times_s)
        displacement = np.abs(np.diff(self.positions_rad, axis=0)).max(axis=1)
        periods = np.maximum(duration, displacement / max_speed_rad_s)
        if np.array_equal(periods, duration):
            return self
        times = [0.0]
        for period in periods.tolist():
            end = times[-1] + period
            if end - times[-1] < period:
                end = math.nextafter(end, math.inf)
            times.append(end)
        return replace(self, times_s=tuple(times))


def load_arm_trajectory(path: str | Path, *, frame_period_s: float = ARM_TXT_FRAME_PERIOD_S,
                        timestamp_path: str | Path | None = None,
                        joint_names: Sequence[str] | None = None) -> ArmTrajectory:
    """Use the first 14 radians columns from a 14-, 31- or 33-column TXT.

    The optional retarget JSON uses joint_names and frames with t_s and q.
    Without it, TXT angles already follow the robot's left-then-right order.
    The optional openloong_moving_arm comment selects one arm for playback.
    """
    positions = []
    moving_arm = None
    with Path(path).open(encoding="utf-8") as source:
        for row, line in enumerate(source, 1):
            data, _, comment = line.partition("#")
            comment = comment.strip()
            if not data.strip() and comment.startswith(ARM_TXT_MOVING_ARM_PREFIX):
                if moving_arm is not None:
                    raise ValueError(f"{path}:{row}: repeated moving arm directive")
                moving_arm = comment[len(ARM_TXT_MOVING_ARM_PREFIX):].strip()
            columns = data.split(";", 1)[0].split()
            if not columns:
                continue
            if len(columns) not in (14, 31, 33):
                raise ValueError(f"{path}:{row}: expected 14, 31 or 33 columns")
            try:
                angles = tuple(map(float, columns[:14]))
            except ValueError as error:
                raise ValueError(f"{path}:{row}: malformed arm angle") from error
            positions.append(angles)
    if not positions:
        raise ValueError(f"{path}: trajectory contains no frames")

    if timestamp_path is None:
        if not math.isfinite(frame_period_s) or frame_period_s <= 0:
            raise ValueError("TXT frame period must be positive")
        times = tuple(i * frame_period_s for i in range(len(positions)))
        return ArmTrajectory(times, tuple(positions), moving_arm=moving_arm)

    sidecar = json.loads(Path(timestamp_path).read_text(encoding="utf-8"))
    if not isinstance(sidecar, dict):
        raise ValueError(f"{timestamp_path}: expected a timestamp object")
    names = sidecar.get("joint_names")
    if (not isinstance(names, list) or len(names) != _ARM_AXES
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != _ARM_AXES):
        raise ValueError(f"{timestamp_path}: expected 14 distinct joint names")
    frames = sidecar.get("frames")
    if not isinstance(frames, list) or len(frames) != len(positions):
        raise ValueError(f"{timestamp_path}: expected one finite timestamp per TXT row")
    try:
        times = [float(frame["t_s"]) for frame in frames]
        sidecar_positions = np.asarray([frame["q"] for frame in frames], dtype=np.float32)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{timestamp_path}: expected each frame to contain t_s and numeric q") from error
    if not np.array_equal(sidecar_positions, np.asarray(positions, dtype=np.float32)):
        raise ValueError(f"{timestamp_path}: joint targets differ from the TXT")
    if joint_names is not None:
        if set(names) != set(joint_names):
            raise ValueError(f"{timestamp_path}: joint names differ from the robot layout")
        order = [names.index(name) for name in joint_names]
        positions = [tuple(row[i] for i in order) for row in positions]
    return ArmTrajectory(tuple(t - times[0] for t in times), tuple(positions), times[0], moving_arm=moving_arm)


def _arm_chains(layout: ModelLayout, tcp_xyz: Sequence[float] = (0.0, 0.0, 0.0)) -> dict[str, KinematicChain]:
    chains = {}
    for side in _ARM_SLICES:
        group = layout.groups[f"{side}_arm"]
        chains[side] = KinematicChain.from_urdf(
            layout.urdf_path, base_link="base_link", end_link=f"{group[-1]}_link",
            active_joints=group, tcp_xyz=tcp_xyz,
        )
    return chains


def _urdf_arm_limits(chains: Mapping[str, KinematicChain]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return left-then-right arm position limits in layout group order."""
    lower: list[float] = []
    upper: list[float] = []
    for side in _ARM_SLICES:
        chain = chains[side]
        selected = list(chain.active_indices)
        lower.extend(chain.lower_limits[selected].tolist())
        upper.extend(chain.upper_limits[selected].tolist())
    return tuple(lower), tuple(upper)


def arm_feedback_indices(layout: ModelLayout) -> tuple[int, ...]:
    """Map left-then-right arm targets to slots in the robot feedback."""
    return tuple(layout.joint_names.index(name) for name in layout.groups["arms"])


def plan_single_arm_trajectory(
    side: str, position_m: Sequence[float], start_q_rad: Sequence[float], *,
    orientation_wxyz: Sequence[float] | None = None,
    tcp_xyz: Sequence[float] = (0.0, 0.0, 0.0),
    layout: ModelLayout | None = None,
) -> ArmTrajectory:
    """Plan a LingLong 2.0 reach to a TCP position in base_link metres.

    The start and each output frame contain left-then-right arm angles in
    radians. The unselected arm uses the starting angles in the plan and the
    initial measured angles in playback. An optional layout reuses the
    caller's LingLong 2.0 model. The TCP offset is
    expressed in the wrist end-link frame. Supplying an orientation also
    constrains the final TCP quaternion in base_link. Frames use the standard
    TXT interval so the result can be played without a timestamp sidecar.
    """
    if side not in _ARM_SLICES:
        raise ValueError("side must be left or right")
    start = np.asarray(start_q_rad)
    if start.shape != (_ARM_AXES,) or start.dtype.kind not in "fiu" or not np.all(np.isfinite(start)):
        raise ValueError("expected 14 finite starting joint angles, left arm first")
    if layout is None:
        layout = load_model_layout("linglong_l_v2")
    chains = _arm_chains(layout, tcp_xyz)
    lower, upper = _position_limits(*_urdf_arm_limits(chains))
    start = _limit_start_pose(start, lower, upper)
    chain = chains[side]
    active = list(chain.active_indices)
    chain_lower, chain_upper = chain.lower_limits, chain.upper_limits
    chain_lower[active], chain_upper[active] = lower[_ARM_SLICES[side]], upper[_ARM_SLICES[side]]
    chain = chain.with_position_limits(chain_lower, chain_upper)
    names = layout.groups["arms"]
    seed = tuple(start[names.index(name)] for name in chain.joint_names)
    orientation = (1.0, 0.0, 0.0, 0.0) if orientation_wxyz is None else orientation_wxyz
    result = chain.inverse(Pose(position_m, orientation), seed, position_only=orientation_wxyz is None)
    if not result.converged:
        raise ValueError(
            f"{side} arm IK did not converge ({result.reason}, position error {result.position_error:.4g} m)"
        )
    goal = start.copy()
    for name, angle in zip(result.joint_names, result.q):
        goal[names.index(name)] = angle
    delta = goal - start
    distance = float(np.max(np.abs(delta)))
    if distance == 0.0:
        return ArmTrajectory((0.0,), (tuple(start),), moving_arm=side)

    speed = layout.control.get("arm_max_speed_rad_s", _ARM_MAX_SPEED_RAD_S)
    # The quintic blend has zero velocity and acceleration at the ends.
    # Its peak slope in normalized time is 1.875.
    steps = math.ceil(1.875 * distance / (speed * ARM_TXT_FRAME_PERIOD_S))
    progress = np.linspace(0.0, 1.0, steps + 1)
    blend = progress**3 * (10.0 + progress * (-15.0 + 6.0 * progress))
    positions = start + blend[:, None] * delta
    positions[-1] = goal
    _check_positions(positions, lower, upper)
    times = tuple(i * ARM_TXT_FRAME_PERIOD_S for i in range(steps + 1))
    return ArmTrajectory(times, tuple(map(tuple, positions)), moving_arm=side)


def prepare_arm_trajectory(
    path: str | Path, *, frame_period_s: float = ARM_TXT_FRAME_PERIOD_S,
    timestamp_path: str | Path | None = None,
) -> tuple[ArmTrajectory, ArmTrajectory, tuple[int, ...], dict]:
    """Return the source, speed-limited plan, joint indices and Plan 301/82 settings.

    Position limits are read from ``robot.urdf``. Speed and send rate come from
    the layout's ``control`` section; no separate arm-limit JSON is used.
    """
    layout = load_model_layout("linglong_l_v2")
    names = layout.groups["arms"]
    lower_rad, upper_rad = _urdf_arm_limits(_arm_chains(layout))
    settings = {
        "lower_rad": lower_rad,
        "upper_rad": upper_rad,
        "max_speed_rad_s": layout.control.get("arm_max_speed_rad_s", _ARM_MAX_SPEED_RAD_S),
        "send_hz": layout.control.get("arm_send_hz", 50.0),
        "limits_source": "urdf",
    }
    source = load_arm_trajectory(path, frame_period_s=frame_period_s,
                                 timestamp_path=timestamp_path, joint_names=names)
    source.validate(settings["lower_rad"], settings["upper_rad"])
    planned = source.with_speed_limit(settings["max_speed_rad_s"])
    arm_ids = arm_feedback_indices(layout)
    return source, planned, arm_ids, settings


def _require_arm_feedback(state: JntSdkState, arm_ids: Sequence[int]) -> None:
    if getattr(state, "source_stale", False):
        raise TimeoutError("robot joint, IMU or locomotion source data stopped updating")
    if state.plan_key != 301:
        raise ValueError(f"robot must be in Plan 301 before sending, current Plan is {state.plan_key}")
    if max(arm_ids) >= len(state.q):
        raise ValueError("arm feedback indices exceed the robot state size")
    driver_error = getattr(state, "driver_error", ())
    if driver_error:
        for joint in arm_ids:
            if driver_error[joint] != 0:
                raise RuntimeError(f"arm joint {joint} reported driver error {driver_error[joint]}")


def play_arm_trajectory(trajectory: ArmTrajectory, arm_ids: Sequence[int], settings: dict,
                        feedback: JntSdkClient, arms: ArmTargetClient, gripper_deg: Sequence[float],
                        *, on_sample: Callable[[dict], None], stop: Event | None = None,
                        max_feedback_gap_s: float = 0.20, hold_final: bool = False) -> None:
    """Validate and send a plan from the measured pose, reporting each sent target.

    The caller selects native arm mode 82 and owns both clients. Setting stop
    interrupts the wait between samples and ends playback after any feedback read.
    Feedback is read during the interval between consecutive sends. Playback
    advances at most one nominal sample per send. A feedback read or scheduling
    overrun exceeding the allowed gap raises ``TimeoutError``.
    ``hold_final`` marks only the terminal frame for intentional pose holding on
    a receiver supporting that extension.
    """
    if stop is not None and stop.is_set():
        return
    lower, upper = _position_limits(settings["lower_rad"], settings["upper_rad"])
    positions = np.asarray(trajectory.positions_rad)
    _check_positions(positions, lower, upper)
    speed = settings["max_speed_rad_s"]
    rate = settings["send_hz"]
    if not all(math.isfinite(value) and value > 0.0 for value in (speed, rate, max_feedback_gap_s)):
        raise ValueError("arm speed, send rate and feedback gap must be finite and positive")
    period = 1.0 / rate
    if not math.isfinite(period):
        raise ValueError("arm send period must be finite")
    # A prepared plan can be a few floating-point ulps above the requested
    # slope after differencing the cumulative segment times.
    displacement = np.abs(np.diff(positions, axis=0))
    allowed = np.diff(trajectory.times_s)[:, None] * speed
    if np.any(displacement > allowed * (1.0 + 1e-9)):
        raise ValueError("trajectory exceeds the configured arm speed limit; prepare it before playback")

    arm_ids = tuple(arm_ids)
    if (len(arm_ids) != _ARM_AXES or any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in arm_ids)
            or len(set(arm_ids)) != _ARM_AXES):
        raise ValueError("expected 14 distinct nonnegative arm feedback indices")
    state = feedback.read_state()
    if stop is not None and stop.is_set():
        return
    _require_arm_feedback(state, arm_ids)
    measured = np.array([state.q[i] for i in arm_ids])
    if not np.all(np.isfinite(measured)):
        raise ValueError("initial arm feedback must be finite")
    initial = tuple(_limit_start_pose(measured, lower, upper).tolist())
    first = trajectory.positions_rad[0]
    held = None
    if trajectory.moving_arm is not None:
        held = _ARM_SLICES["right" if trajectory.moving_arm == "left" else "left"]
        first = first[:held.start] + initial[held] + first[held.stop:]
    approach_s = max(abs(b - a) for a, b in zip(initial, first)) / speed
    duration = approach_s + trajectory.duration_s
    if not math.isfinite(duration):
        raise ValueError("total arm playback duration must be finite")
    sent_samples = 0
    elapsed = 0.0
    grippers = {"left_gripper_deg": gripper_deg[0], "right_gripper_deg": gripper_deg[1]}
    while stop is None or not stop.is_set():
        finished = elapsed >= duration
        if finished:
            target = trajectory.positions_rad[-1]
        elif elapsed < approach_s:
            weight = elapsed / approach_s
            target = tuple(a + (b - a) * weight for a, b in zip(initial, first))
        else:
            target = trajectory.sample(elapsed - approach_s)
        if held is not None:
            target = target[:held.start] + initial[held] + target[held.stop:]
        if stop is not None and stop.is_set():
            return
        if hold_final and finished:
            grippers["hold_after"] = True
        arms.send(target, **grippers)
        next_send_at = time.monotonic() + period
        on_sample({
            "playback_s": elapsed, "feedback_timestamp": state.timestamp, "target_q": target,
            "actual_q": [state.q[i] for i in arm_ids],
            "imu_rpy": state.imu.rpy, "imu_gyro": state.imu.gyro, "imu_acc": state.imu.acc,
        })
        if finished:
            return

        read_started_at = time.monotonic()
        try:
            state = feedback.read_state()
        except TimeoutError:
            if stop is not None and stop.is_set():
                return
            raise
        if stop is not None and stop.is_set():
            return
        now = time.monotonic()
        if now - read_started_at > max_feedback_gap_s:
            raise TimeoutError(f"arm playback feedback gap exceeded {max_feedback_gap_s:g} s")
        _require_arm_feedback(state, arm_ids)
        wait = next_send_at - now
        if wait > 0:
            if stop is None:
                time.sleep(wait)
            elif stop.wait(wait):
                return
        if time.monotonic() - next_send_at > max_feedback_gap_s:
            raise TimeoutError(f"arm playback feedback gap exceeded {max_feedback_gap_s:g} s")
        sent_samples += 1
        elapsed = min(sent_samples / rate, duration)

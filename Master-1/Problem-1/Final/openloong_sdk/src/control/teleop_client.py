"""Plan 301 (plan_teleop_wbc) UDP 7667 upper-body/hand/head streaming client with UDP 8006 telemetry."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
import math
import socket
from threading import Event
import time
from typing import TYPE_CHECKING

import numpy as np

from ..kinematics import Pose
from .feedback_client import FeedbackClient, _MAX_FEEDBACK_GAP_S, _validate_timeout
from .teleop_protocol import MocapFrame, encode_head_pose
from .types import (
    ARM_JOINT_NAMES,
    HEAD_JOINT_NAMES,
    JntSdkState,
    JointConnection,
    JointValidationError,
    number,
    vector,
)

if TYPE_CHECKING:
    from ..common import Configs

__all__ = ["TeleopClient"]


def _quintic_blend(progress: float) -> float:
    u = max(0.0, min(1.0, progress))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


class TeleopClient(FeedbackClient):
    """Plan 301 (plan_teleop_wbc) client owning UDP 8006 telemetry and UDP 7667 MocapFrame streaming.

    Lower-body standing (34) and walking (35) balance remain owned by plan_teleop_wbc on the robot.
    """

    def __init__(
        self,
        host: str | JointConnection,
        port: int | None = None,
        *,
        command_port: int | None = None,
        configs: Configs | None = None,
        timeout: float = 1.0,
        max_speed_rad_s: float | None = None,
        head_max_speed_rad_s: float | None = None,
        lead_in_min_s: float = 0.4,
        max_feedback_gap_s: float = 0.20,
        clamp_to_limits: bool = True,
    ) -> None:
        _validate_timeout(timeout)
        if isinstance(host, JointConnection):
            if port is not None or command_port is not None:
                raise ValueError("set feedback_port and command_port on the connection")
            host, port, command_port = host.host, host.feedback_port, host.command_port
        if configs is None:
            from ..common import Configs

            configs = Configs.load()
        teleop = configs.teleop
        if teleop is None:
            raise ValueError(f"{configs.model}: param.json has no teleop endpoint for this robot")

        fb_port = teleop.feedback_port if port is None else port
        cmd_port = teleop.command_port if command_port is None else command_port
        connection = JointConnection(host, feedback_port=fb_port, command_port=cmd_port)
        assert connection.command_port is not None

        self._plan_key = teleop.plan_key
        self._arm_slots = tuple(configs.joint_index(name) for name in ARM_JOINT_NAMES)
        self._head_slots = tuple(configs.joint_index(name) for name in HEAD_JOINT_NAMES)
        self._arm_lower = np.array([max(-3.14, configs.limits.q_lower[i]) for i in self._arm_slots], dtype=float)
        self._arm_upper = np.array([min(3.14, configs.limits.q_upper[i]) for i in self._arm_slots], dtype=float)
        self._head_lower = np.array(teleop.head_q_lower, dtype=float)
        self._head_upper = np.array(teleop.head_q_upper, dtype=float)

        self._max_speed = number(
            teleop.arm_max_speed_rad_s if max_speed_rad_s is None else max_speed_rad_s, "max_speed_rad_s"
        )
        self._head_max_speed = number(
            teleop.head_max_speed_rad_s if head_max_speed_rad_s is None else head_max_speed_rad_s,
            "head_max_speed_rad_s",
        )
        if self._max_speed <= 0 or self._head_max_speed <= 0:
            raise ValueError("arm and head speed limits must be positive")
        self._nominal_dt = 1.0 / teleop.arm_send_hz
        self._lead_in_min_s = number(lead_in_min_s, "lead_in_min_s", minimum=0.0)
        self._max_feedback_gap_s = number(max_feedback_gap_s, "max_feedback_gap_s", minimum=0.01)
        self._clamp = bool(clamp_to_limits)

        self._mocap_index = 0
        self._started_at: float | None = None
        self._last_step_at: float | None = None
        self._lead_in_s: float = 0.0
        self._entry_arm: np.ndarray | None = None
        self._current_arm: np.ndarray | None = None
        self._current_grippers: tuple[float, float] = (0.0, 0.0)
        self._current_head: np.ndarray | None = None
        self._head_anchor_frames = 0

        resolved_ip = socket.gethostbyname(connection.host)
        self._cmd_address = (resolved_ip, connection.command_port)
        self._cmd_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            super().__init__(
                connection,
                configs=configs,
                timeout=timeout,
                _configured_hand_dofs=teleop.hand_dofs,
            )
        except BaseException:
            self._cmd_socket.close()
            raise

    @property
    def configs(self) -> Configs:
        assert self._configs is not None
        return self._configs

    def _on_after_close(self) -> None:
        self._reset_stream_locked()
        self._cmd_socket.close()

    def _on_clock_reset(self) -> None:
        self._reset_stream_locked()

    def _reset_stream_locked(self) -> None:
        self._started_at = None
        self._last_step_at = None
        self._lead_in_s = 0.0
        self._entry_arm = None
        self._current_arm = None
        self._current_head = None
        self._head_anchor_frames = 0

    def reset_stream(self) -> None:
        """Reset startup lead-in and head-reference anchor state for a new motion segment."""
        with self._io_lock:
            self._reset_stream_locked()

    def check_ready(self) -> JntSdkState:
        """Read fresh UDP 8006 feedback and verify Plan 301 identity and upper-body driver health."""
        with self._io_lock:
            self._next_probe = 0.0
            state = self._read_state(timeout=self._timeout, probe=True, drain=True)
            self._validate_teleop_ready(state, self._arm_slots + self._head_slots)
            return state

    def send_upper_body(
        self,
        arm_angles: Iterable[float],
        *,
        left_gripper_deg: float = 0.0,
        right_gripper_deg: float = 0.0,
        head_angles: Iterable[float] | None = None,
        dt_s: float | None = None,
    ) -> dict:
        """Validate UDP 8006 feedback, apply C^2 lead-in & slew-rate guards, and send one UDP 7667 frame.

        Returns a telemetry/command summary dict containing ``elapsed_s``, ``feedback_timestamp``,
        ``target_q``, ``actual_q``, ``gripper_deg``, ``head_q``, and ``imu_rpy``.
        """
        with self._io_lock:
            if self._closed:
                raise RuntimeError("teleop client is closed")
            desired_arm = self._bound_arm(arm_angles)
            left_deg = float(np.clip(number(left_gripper_deg, "left_gripper_deg"), 0.0, 90.0)
                             if self._clamp else number(left_gripper_deg, "left_gripper_deg"))
            right_deg = float(np.clip(number(right_gripper_deg, "right_gripper_deg"), 0.0, 90.0)
                              if self._clamp else number(right_gripper_deg, "right_gripper_deg"))
            if not (0.0 <= left_deg <= 90.0 and 0.0 <= right_deg <= 90.0):
                raise JointValidationError("left_gripper_deg and right_gripper_deg must be within [0, 90] degrees")
            desired_head = None if head_angles is None else self._bound_head(head_angles)

            need_drain = (
                self._started_at is None
                or self._last_step_at is None
                or (time.monotonic() - self._last_step_at >= _MAX_FEEDBACK_GAP_S)
            )
            if need_drain:
                self._next_probe = 0.0
            fb_timeout = min(self._timeout, self._max_feedback_gap_s)
            read_t0 = time.monotonic()
            state = self._read_state(timeout=fb_timeout, probe=True, drain=need_drain)
            if time.monotonic() - read_t0 > self._max_feedback_gap_s:
                raise TimeoutError(f"teleop feedback gap exceeded {self._max_feedback_gap_s:g} s")
            check_slots = self._arm_slots + (self._head_slots if desired_head is not None else ())
            self._validate_teleop_ready(state, check_slots)

            now = time.monotonic()
            if self._started_at is None:
                measured = np.array([state.q[i] for i in self._arm_slots], dtype=float)
                self._entry_arm = np.clip(measured, self._arm_lower, self._arm_upper)
                self._current_arm = self._entry_arm.copy()
                max_delta = float(np.max(np.abs(desired_arm - self._entry_arm)))
                self._lead_in_s = (
                    max(self._lead_in_min_s, 1.875 * max_delta / self._max_speed)
                    if max_delta > 1e-4 else 0.0
                )
                self._started_at = now
                step_dt = self._nominal_dt if dt_s is None else number(dt_s, "dt_s", minimum=1e-4)
            else:
                assert self._last_step_at is not None
                step_dt = (now - self._last_step_at) if dt_s is None else number(dt_s, "dt_s", minimum=1e-4)
                step_dt = max(1e-4, min(step_dt, self._max_feedback_gap_s))
            self._last_step_at = now

            elapsed = now - self._started_at
            assert self._entry_arm is not None and self._current_arm is not None
            if elapsed < self._lead_in_s and self._lead_in_s > 0.0:
                w = _quintic_blend(elapsed / self._lead_in_s)
                blended_arm = self._entry_arm + w * (desired_arm - self._entry_arm)
            else:
                blended_arm = desired_arm

            max_arm_step = self._max_speed * step_dt
            cmd_arm = self._current_arm + np.clip(blended_arm - self._current_arm, -max_arm_step, max_arm_step)
            cmd_arm = np.clip(cmd_arm, self._arm_lower, self._arm_upper)
            self._current_arm = cmd_arm
            self._current_grippers = (left_deg, right_deg)

            cmd_head_tuple: tuple[float, float] | None = None
            if desired_head is not None:
                if self._current_head is None:
                    self._current_head = np.zeros(2, dtype=float)
                # Hold identity (0, 0) for the first two frames so plan_teleop_wbc captures zero reference.
                if self._head_anchor_frames < 2:
                    self._head_anchor_frames += 1
                    cmd_head_tuple = (0.0, 0.0)
                else:
                    max_head_step = self._head_max_speed * step_dt
                    cmd_head = self._current_head + np.clip(
                        desired_head - self._current_head, -max_head_step, max_head_step
                    )
                    cmd_head = np.clip(cmd_head, self._head_lower, self._head_upper)
                    self._current_head = cmd_head
                    cmd_head_tuple = (float(cmd_head[0]), float(cmd_head[1]))

            target_tuple = tuple(float(x) for x in cmd_arm)
            self._transmit_mocap(
                target_tuple,
                left_gripper_deg=left_deg,
                right_gripper_deg=right_deg,
                head_angles=cmd_head_tuple,
            )
            return {
                "elapsed_s": elapsed,
                "feedback_timestamp": state.timestamp,
                "target_q": target_tuple,
                "actual_q": [state.q[i] for i in self._arm_slots],
                "gripper_deg": self._current_grippers,
                "head_q": cmd_head_tuple,
                "imu_rpy": state.imu.rpy,
            }

    def send_mocap_frame(
        self,
        angles: Iterable[float],
        *,
        left_gripper_deg: float = 0.0,
        right_gripper_deg: float = 0.0,
        head_angles: Iterable[float] | None = None,
        pelvis: Pose | None = None,
        left_wrist: Pose | None = None,
        right_wrist: Pose | None = None,
    ) -> MocapFrame:
        """Transmit one validated MocapFrame packet directly to UDP 7667."""
        with self._io_lock:
            if self._closed:
                raise RuntimeError("teleop client is closed")
            return self._transmit_mocap(
                angles,
                left_gripper_deg=left_gripper_deg,
                right_gripper_deg=right_gripper_deg,
                head_angles=head_angles,
                pelvis=pelvis,
                left_wrist=left_wrist,
                right_wrist=right_wrist,
            )

    def hold(self, duration_s: float, *, stop: Event | None = None) -> None:
        """Keep streaming the latest upper-body pose at arm_send_hz for ``duration_s`` seconds.

        Stock ``plan_teleop_wbc`` smoothly exits mode 82 back to 81 if UDP 7667
        goes quiet for ``picoTimeoutMs`` (default 500 ms).
        """
        hold_time = number(duration_s, "duration_s", minimum=0.0)
        if self._current_arm is None or hold_time <= 0.0:
            return
        deadline = time.monotonic() + hold_time
        target_arm = tuple(float(x) for x in self._current_arm)
        head_arg = (
            (float(self._current_head[0]), float(self._current_head[1]))
            if self._current_head is not None
            else None
        )
        while (stop is None or not stop.is_set()) and time.monotonic() < deadline:
            next_tick = time.monotonic() + self._nominal_dt
            self.send_upper_body(
                target_arm,
                left_gripper_deg=self._current_grippers[0],
                right_gripper_deg=self._current_grippers[1],
                head_angles=head_arg,
            )
            wait = min(next_tick, deadline) - time.monotonic()
            if wait > 0:
                if stop is None:
                    time.sleep(wait)
                elif stop.wait(wait):
                    return

    def _transmit_mocap(
        self,
        angles: Iterable[float],
        *,
        left_gripper_deg: float = 0.0,
        right_gripper_deg: float = 0.0,
        head_angles: Iterable[float] | None = None,
        pelvis: Pose | None = None,
        left_wrist: Pose | None = None,
        right_wrist: Pose | None = None,
    ) -> MocapFrame:
        arms = vector(angles, "arm angles", size=14)
        if any(abs(q) > math.pi for q in arms):
            raise ValueError("arm angles must be within [-pi, pi] rad")
        left_deg = number(left_gripper_deg, "left_gripper_deg")
        right_deg = number(right_gripper_deg, "right_gripper_deg")
        if not (0.0 <= left_deg <= 90.0 and 0.0 <= right_deg <= 90.0):
            raise ValueError("left_gripper_deg and right_gripper_deg must be within [0, 90] degrees")
        if (left_wrist is None) != (right_wrist is None):
            raise ValueError("left_wrist and right_wrist poses must be supplied together")

        left_hand: tuple[float, ...] = ()
        right_hand: tuple[float, ...] = ()
        if head_angles is not None:
            yaw, pitch = vector(head_angles, "head_angles", size=2)
            left_hand = encode_head_pose(yaw, pitch, pelvis=pelvis, left_wrist=left_wrist)
            if right_wrist is not None:
                pelvis_pose = Pose((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)) if pelvis is None else pelvis
                right_hand = (*pelvis_pose.position, *pelvis_pose.quaternion,
                              *right_wrist.position, *right_wrist.quaternion)
        elif left_wrist is not None and right_wrist is not None:
            pelvis_pose = Pose((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)) if pelvis is None else pelvis
            left_hand = (*pelvis_pose.position, *pelvis_pose.quaternion,
                         *left_wrist.position, *left_wrist.quaternion)
            right_hand = (*pelvis_pose.position, *pelvis_pose.quaternion,
                          *right_wrist.position, *right_wrist.quaternion)

        frame = MocapFrame(
            index=self._mocap_index,
            body_pos_w=(0.0, 0.0, 0.0),
            body_lin_vel_w=(0.0, 0.0, 0.0),
            body_quat_w=(1.0, 0.0, 0.0, 0.0),
            body_ang_vel_w=(0.0, 0.0, 0.0),
            joint_pos=(0.0,) * 12 + arms,
            joint_vel=(),
            left_hand=left_hand,
            right_hand=right_hand,
            left_gripper_deg=left_deg,
            right_gripper_deg=right_deg,
            tracking_phase=0,
        )
        self._cmd_socket.sendto(frame.encode(), self._cmd_address)
        self._mocap_index += 1
        return frame

    def _bound_arm(self, values: Iterable[float]) -> np.ndarray:
        arr = np.asarray(vector(values, "arm_angles", size=14), dtype=float)
        if self._clamp:
            return np.clip(arr, self._arm_lower, self._arm_upper)
        outside = np.flatnonzero((arr < self._arm_lower) | (arr > self._arm_upper))
        if outside.size:
            i = int(outside[0])
            raise JointValidationError(
                f"{ARM_JOINT_NAMES[i]}: {arr[i]:g} rad outside [{self._arm_lower[i]:g}, {self._arm_upper[i]:g}] rad"
            )
        return arr

    def _bound_head(self, values: Iterable[float]) -> np.ndarray:
        arr = np.asarray(vector(values, "head_angles", size=2), dtype=float)
        if self._clamp:
            return np.clip(arr, self._head_lower, self._head_upper)
        outside = np.flatnonzero((arr < self._head_lower) | (arr > self._head_upper))
        if outside.size:
            i = int(outside[0])
            raise JointValidationError(
                f"{HEAD_JOINT_NAMES[i]}: {arr[i]:g} rad outside [{self._head_lower[i]:g}, {self._head_upper[i]:g}] rad"
            )
        return arr

    def _validate_teleop_ready(self, state: JntSdkState, check_slots: Sequence[int]) -> None:
        if state.plan_key != self._plan_key:
            raise JointValidationError(
                f"robot must be in Plan {self._plan_key} before sending, current Plan is {state.plan_key}"
            )
        if state.run_state & 0x02:
            raise JointValidationError(f"native run state reports a fault: {state.run_state:#x}")
        for slot in check_slots:
            if state.driver_error[slot] != 0:
                raise RuntimeError(
                    f"joint {slot} ({self.configs.joint_order[slot]}) reported driver error {state.driver_error[slot]}"
                )

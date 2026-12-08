"""Native joint feedback, control inputs and validation."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import KW_ONLY, dataclass
import math
from numbers import Real


UINT64_MAX = (1 << 64) - 1
FLOAT32_MAX = 3.4028234663852886e38

# The UDP body has no names or map: both feedback and commands use these
# logical slots even when individual actuators are absent.
LOGICAL_JOINT_ORDER = (
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
    "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
    "head_yaw", "head_pitch", "waist_yaw", "waist_pitch", "waist_roll",
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
)
LOGICAL_JOINT_COUNT = len(LOGICAL_JOINT_ORDER)
ARM_JOINT_NAMES = LOGICAL_JOINT_ORDER[:14]
HEAD_JOINT_NAMES = LOGICAL_JOINT_ORDER[14:16]


class JointValidationError(ValueError):
    """A layout, mode, value, or coordinate-space contract was violated."""


def integer(value: int, name: str, *, minimum: int = 0, maximum: int = UINT64_MAX) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise JointValidationError(f"{name} must be an integer in {minimum}..{maximum}")
    return value


def number(value: float, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise JointValidationError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise JointValidationError(f"{name} must be finite" + (f" and >= {minimum}" if minimum is not None else ""))
    return result


def vector(values: Iterable[float], name: str, *, size: int | None = None,
           minimum: float | None = None) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise JointValidationError(f"{name} must be a numeric vector")
    try:
        result = tuple(number(value, name, minimum=minimum) for value in values)
    except TypeError as error:
        raise JointValidationError(f"{name} must be a numeric vector") from error
    if size is not None and len(result) != size:
        raise JointValidationError(f"{name} requires {size} values, got {len(result)}")
    if any(abs(value) > FLOAT32_MAX for value in result):
        raise JointValidationError(f"{name} exceeds float32 range")
    return result


def _text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise JointValidationError(f"{name} must be a nonempty string")
    return value


@dataclass(frozen=True)
class JointConnection:
    """Address of the native joint feedback (UDP 8006) and optional teleop command (UDP 7667) endpoints."""

    host: str
    _: KW_ONLY
    feedback_port: int | None = 8006
    command_port: int | None = None

    def __post_init__(self) -> None:
        _text(self.host, "host")
        if self.feedback_port is not None:
            integer(self.feedback_port, "feedback_port", minimum=1, maximum=65535)
        if self.command_port is not None:
            integer(self.command_port, "command_port", minimum=1, maximum=65535)
            if self.feedback_port is not None and self.command_port == self.feedback_port:
                raise JointValidationError("feedback_port and command_port must be distinct")


@dataclass(frozen=True)
class ImuState:
    """Body-frame FLU IMU telemetry from the native Plan 23 packet.

    ``rpy`` is ``(roll, pitch, yaw)`` in radians using ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``
    (extrinsic X-Y-Z / intrinsic Z-Y-X, matching :meth:`Pose.from_rpy`). ``gyro`` is
    body-frame angular velocity in rad/s. ``acc`` is body-frame proper acceleration
    forwarded from the robot interface (approximately ``(0, 0, +9.81)`` at level rest).
    """

    rpy: tuple[float, ...]
    gyro: tuple[float, ...]
    acc: tuple[float, ...]
    # Packet assembly / host dequeue times. These do not date the IMU measurement itself.
    timestamp: float | None = None
    received_monotonic_ns: int | None = None

    def __post_init__(self) -> None:
        for field in ("rpy", "gyro", "acc"):
            object.__setattr__(self, field, vector(getattr(self, field), field, size=3))

    @property
    def quaternion(self) -> tuple[float, float, float, float]:
        """Unit ``(w, x, y, z)`` body-to-world orientation corresponding to ``rpy``."""
        roll, pitch, yaw = (0.5 * angle for angle in self.rpy)
        sr, cr = math.sin(roll), math.cos(roll)
        sp, cp = math.sin(pitch), math.cos(pitch)
        sy, cy = math.sin(yaw), math.cos(yaw)
        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy
        norm = math.hypot(w, x, y, z)
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
        return (-w, -x, -y, -z) if w < 0.0 else (w, x, y, z)

    @property
    def projected_gravity(self) -> tuple[float, float, float]:
        """Unit world-down vector ``(0, 0, -1)`` expressed in the body FLU frame."""
        roll, pitch, _ = self.rpy
        return (
            math.sin(pitch),
            -math.sin(roll) * math.cos(pitch),
            -math.cos(roll) * math.cos(pitch),
        )


@dataclass(frozen=True)
class MotorState:
    """One logical axis of the native feedback packet."""
    name: str
    index: int
    timestamp: float
    received_monotonic_ns: int | None
    q: float
    dq: float
    tau: float
    target_q: float
    target_dq: float
    target_tau: float
    driver_temperature: int
    driver_state: int
    driver_error: int


@dataclass(frozen=True)
class FingerState:
    """One hand channel in native position units."""
    side: str
    index: int
    timestamp: float
    received_monotonic_ns: int | None
    position: float
    target_position: float


@dataclass(frozen=True)
class MotorsState:
    """Logical joint values and driver diagnostics in the configured slot order."""
    timestamp: float
    received_monotonic_ns: int | None
    plan_key: int
    plan_name: str
    q: tuple[float, ...]
    dq: tuple[float, ...]
    tau: tuple[float, ...]
    target_q: tuple[float, ...]
    target_dq: tuple[float, ...]
    target_tau: tuple[float, ...]
    driver_temperature: tuple[int, ...]
    driver_state: tuple[int, ...]
    driver_error: tuple[int, ...]


@dataclass(frozen=True)
class FingersState:
    """Actual and echoed hand targets in each hand's native channel order."""
    timestamp: float
    received_monotonic_ns: int | None
    plan_key: int
    plan_name: str
    left_fingers: tuple[float, ...]
    right_fingers: tuple[float, ...]
    target_left_fingers: tuple[float, ...]
    target_right_fingers: tuple[float, ...]


@dataclass(frozen=True)
class JntSdkState:
    """One interface feedback packet in the robot's virtual-joint order.

    ``timestamp`` is the robot interface's packet assembly time in seconds.
    ``received_monotonic_ns`` is the local time at which the client dequeued
    the datagram.
    """

    timestamp: float
    received_monotonic_ns: int | None
    operator_key: int
    plan_key: int
    plan_name: str
    run_state: int
    task_state: int
    joystick: tuple[float, ...]
    imu: ImuState
    q: tuple[float, ...]
    dq: tuple[float, ...]
    tau: tuple[float, ...]
    driver_temperature: tuple[int, ...]
    driver_state: tuple[int, ...]
    driver_error: tuple[int, ...]
    target_q: tuple[float, ...]
    target_dq: tuple[float, ...]
    target_tau: tuple[float, ...]
    left_fingers: tuple[float, ...]
    right_fingers: tuple[float, ...]
    target_left_fingers: tuple[float, ...]
    target_right_fingers: tuple[float, ...]

    @property
    def motors(self) -> MotorsState:
        return MotorsState(self.timestamp, self.received_monotonic_ns, self.plan_key, self.plan_name,
                          self.q, self.dq, self.tau, self.target_q, self.target_dq, self.target_tau,
                          self.driver_temperature, self.driver_state, self.driver_error)

    @property
    def fingers(self) -> FingersState:
        return FingersState(self.timestamp, self.received_monotonic_ns, self.plan_key, self.plan_name,
                           self.left_fingers, self.right_fingers, self.target_left_fingers, self.target_right_fingers)

    def _motor_at(self, i: int) -> MotorState:
        return MotorState(LOGICAL_JOINT_ORDER[i], i, self.timestamp, self.received_monotonic_ns,
                          self.q[i], self.dq[i], self.tau[i], self.target_q[i], self.target_dq[i],
                          self.target_tau[i], self.driver_temperature[i], self.driver_state[i], self.driver_error[i])

    def _finger_at(self, side: str, index: int) -> FingerState:
        positions, targets = ((self.left_fingers, self.target_left_fingers) if side == "left"
                              else (self.right_fingers, self.target_right_fingers))
        integer(index, f"{side} finger index", maximum=len(positions) - 1)
        return FingerState(side, index, self.timestamp, self.received_monotonic_ns, positions[index], targets[index])

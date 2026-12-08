"""Big-endian UDP 7667 MocapFrame wire codec and head quaternion mapping for Plan 301 (plan_teleop_wbc)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
import struct
import time

from ..kinematics import Pose
from .types import FLOAT32_MAX

__all__ = [
    "MAX_ARRAY_LENGTH",
    "MAX_PACKET_BYTES",
    "MOCAP_FINGERPRINT",
    "MocapDecodeError",
    "MocapFrame",
    "decode_head_angles",
    "decode_mocap_frame",
    "encode_head_pose",
    "encode_mocap_frame",
]

MOCAP_FINGERPRINT = 0x85314C801694DA8A
MAX_PACKET_BYTES = 4096
_BASE_PACKET_BYTES = 92
MAX_ARRAY_LENGTH = (MAX_PACKET_BYTES - _BASE_PACKET_BYTES) // 4
_HEADER = struct.Struct(">Qi13f")
_LENGTH = struct.Struct(">i")
_TRAILER = struct.Struct(">ffi")
_ARRAY_NAMES = ("joint_pos", "joint_vel", "left_hand", "right_hand")


class MocapDecodeError(ValueError):
    """A datagram cannot be used as a complete, finite MocapFrame."""


def _integer(value: object, name: str, *, metadata: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise MocapDecodeError(f"{name} must be an integer")
    parsed = int(value)
    if metadata:
        if parsed < 0:
            raise MocapDecodeError(f"{name} must be nonnegative")
    elif not -(1 << 31) <= parsed < (1 << 31):
        raise MocapDecodeError(f"{name} must fit a signed 32-bit integer")
    return parsed


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise MocapDecodeError(f"{name} must contain finite float32 numbers")
    try:
        parsed = float(value)
    except (OverflowError, ValueError) as error:
        raise MocapDecodeError(f"{name} must contain finite float32 numbers") from error
    if not math.isfinite(parsed) or abs(parsed) > FLOAT32_MAX:
        raise MocapDecodeError(f"{name} must contain finite float32 numbers")
    return parsed


def _vector(values: object, name: str, size: int | None = None) -> tuple[float, ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise MocapDecodeError(f"{name} must be a numeric vector")
    try:
        result = []
        for item in values:
            if len(result) >= (size if size is not None else MAX_ARRAY_LENGTH):
                raise MocapDecodeError(f"{name} has an invalid length")
            result.append(_number(item, name))
    except TypeError as error:
        raise MocapDecodeError(f"{name} must be a numeric vector") from error
    if size is not None and len(result) != size:
        raise MocapDecodeError(f"{name} must have length {size}")
    return tuple(result)


def _quaternion_valid(values: tuple[float, ...]) -> bool:
    return math.hypot(*values) > 0.5


def encode_head_pose(
    head_yaw: float,
    head_pitch: float,
    *,
    pelvis: Pose | None = None,
    left_wrist: Pose | None = None,
) -> tuple[float, ...]:
    """Encode robot (head_yaw, head_pitch) rad into MocapFrame.left_hand[0:21].

    In plan_teleop_wbc.cpp (applyHeadControl), relative head orientation
    qDelta = (q_pelvis^-1 * q_head) * q_ref^-1 is converted via ZYX Euler
    quatToRpy(qDelta) = (roll_x, pitch_y, yaw_z), mapping:
      robot head_yaw   = +delta_rpy[1] (pitch_y)
      robot head_pitch = -delta_rpy[0] (roll_x)
    When q_ref is anchored at identity (0, 0), setting roll_x = -head_pitch and
    pitch_y = +head_yaw with yaw_z = 0 reproduces (head_yaw, head_pitch) without
    cross-axis Euler coupling for |head_yaw| < pi/2.
    """
    yaw = _number(head_yaw, "head_yaw")
    pitch = _number(head_pitch, "head_pitch")
    if abs(yaw) >= 0.5 * math.pi:
        raise ValueError("head_yaw must be within (-pi/2, pi/2) rad")
    pelvis_pose = Pose((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)) if pelvis is None else pelvis
    local_head = Pose.from_rpy((0.0, 0.0, 0.0), (-pitch, yaw, 0.0))
    world_head = Pose.from_matrix(pelvis_pose.matrix @ local_head.matrix)
    wrist_slot = (0.0,) * 7 if left_wrist is None else (*left_wrist.position, *left_wrist.quaternion)
    return (*pelvis_pose.position, *pelvis_pose.quaternion, *wrist_slot, *world_head.position, *world_head.quaternion)


def decode_head_angles(
    frame: MocapFrame,
    *,
    reference_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> tuple[float, float] | None:
    """Decode (head_yaw, head_pitch) rad using plan_teleop_wbc's exact quaternion math."""
    if not frame.head_valid:
        return None
    pelvis = frame.pelvis
    head = frame.head
    assert pelvis is not None and head is not None
    ref = Pose((0.0, 0.0, 0.0), reference_quat)
    p_inv = Pose(
        pelvis.position,
        (pelvis.quaternion[0], -pelvis.quaternion[1], -pelvis.quaternion[2], -pelvis.quaternion[3]),
    )
    r_inv = Pose((0.0, 0.0, 0.0), (ref.quaternion[0], -ref.quaternion[1], -ref.quaternion[2], -ref.quaternion[3]))
    rel_matrix = Pose.from_matrix(p_inv.matrix @ head.matrix)
    delta = Pose.from_matrix(rel_matrix.matrix @ r_inv.matrix)
    w, x, y, z = delta.quaternion
    sin_pitch = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    roll_x = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch_y = math.asin(sin_pitch)
    return (pitch_y, -roll_x)


@dataclass(frozen=True, slots=True)
class MocapFrame:
    """Bounded representation of the UDP 7667 MocapFrame packet."""

    index: int
    body_pos_w: tuple[float, ...]
    body_lin_vel_w: tuple[float, ...]
    body_quat_w: tuple[float, ...]
    body_ang_vel_w: tuple[float, ...]
    joint_pos: tuple[float, ...]
    joint_vel: tuple[float, ...]
    left_hand: tuple[float, ...]
    right_hand: tuple[float, ...]
    left_gripper_deg: float
    right_gripper_deg: float
    tracking_phase: int = 0
    received_monotonic_ns: int | None = None

    def __post_init__(self) -> None:
        for name in ("index", "tracking_phase"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        for name, size in (("body_pos_w", 3), ("body_lin_vel_w", 3),
                           ("body_quat_w", 4), ("body_ang_vel_w", 3)):
            object.__setattr__(self, name, _vector(getattr(self, name), name, size))
        for name in _ARRAY_NAMES:
            object.__setattr__(self, name, _vector(getattr(self, name), name))
        if len(self.joint_pos) < 26:
            raise MocapDecodeError("joint_pos must contain at least 26 retargeted joints")
        if _BASE_PACKET_BYTES + 4 * sum(len(getattr(self, name)) for name in _ARRAY_NAMES) > MAX_PACKET_BYTES:
            raise MocapDecodeError("MocapFrame exceeds the 4096-byte packet limit")
        for name in ("left_gripper_deg", "right_gripper_deg"):
            object.__setattr__(self, name, _number(getattr(self, name), name))
        if self.received_monotonic_ns is not None:
            object.__setattr__(self, "received_monotonic_ns", _integer(
                self.received_monotonic_ns, "received_monotonic_ns", metadata=True))

    @property
    def sequence(self) -> int:
        return self.index

    @property
    def upper_joints(self) -> tuple[float, ...]:
        """The 14 dual-arm target angles (left 7, then right 7) in radians."""
        return self.joint_pos[12:26]

    @staticmethod
    def _pose(values: tuple[float, ...], offset: int) -> Pose | None:
        if len(values) < offset + 7 or not _quaternion_valid(values[offset + 3:offset + 7]):
            return None
        return Pose(values[offset:offset + 3], values[offset + 3:offset + 7])

    @property
    def raw_wbc_valid(self) -> bool:
        return all(
            len(values) >= 14 and all(_quaternion_valid(values[offset + 3:offset + 7]) for offset in (0, 7))
            for values in (self.left_hand, self.right_hand)
        )

    @property
    def head_valid(self) -> bool:
        return len(self.left_hand) >= 21 and all(
            _quaternion_valid(self.left_hand[offset + 3:offset + 7]) for offset in (0, 14)
        )

    @property
    def pelvis(self) -> Pose | None:
        return self._pose(self.left_hand, 0)

    @property
    def left_wrist(self) -> Pose | None:
        return self._pose(self.left_hand, 7)

    @property
    def right_wrist(self) -> Pose | None:
        return self._pose(self.right_hand, 7)

    @property
    def head(self) -> Pose | None:
        return self._pose(self.left_hand, 14)

    def encode(self) -> bytes:
        return encode_mocap_frame(self)

    @classmethod
    def decode(cls, payload: bytes, *, received_monotonic_ns: int | None = None) -> MocapFrame:
        return decode_mocap_frame(payload, received_monotonic_ns=received_monotonic_ns)


def encode_mocap_frame(frame: MocapFrame) -> bytes:
    """Encode the upstream LCM payload directly, without an LCM UDP envelope."""
    if not isinstance(frame, MocapFrame):
        raise TypeError("frame must be a MocapFrame")
    chunks = [_HEADER.pack(
        MOCAP_FINGERPRINT, frame.index, *frame.body_pos_w,
        *frame.body_lin_vel_w, *frame.body_quat_w, *frame.body_ang_vel_w,
    )]
    for name in _ARRAY_NAMES:
        values = getattr(frame, name)
        chunks.append(_LENGTH.pack(len(values)))
        if values:
            chunks.append(struct.pack(f">{len(values)}f", *values))
    chunks.append(_TRAILER.pack(frame.left_gripper_deg, frame.right_gripper_deg, frame.tracking_phase))
    return b"".join(chunks)


def decode_mocap_frame(payload: bytes, *, received_monotonic_ns: int | None = None) -> MocapFrame:
    """Validate a complete bounded datagram before constructing its snapshot."""
    if received_monotonic_ns is None:
        received_monotonic_ns = time.monotonic_ns()
    try:
        data = memoryview(payload).cast("B")
    except (TypeError, ValueError) as error:
        raise MocapDecodeError("payload must be contiguous bytes") from error
    if not _BASE_PACKET_BYTES <= len(data) <= MAX_PACKET_BYTES:
        raise MocapDecodeError("MocapFrame packet length must be 92..4096 bytes")
    header = _HEADER.unpack_from(data)
    if header[0] != MOCAP_FINGERPRINT:
        raise MocapDecodeError("unknown MocapFrame fingerprint")
    position = _HEADER.size
    arrays = {}
    for name in _ARRAY_NAMES:
        if position + 4 > len(data):
            raise MocapDecodeError(f"truncated {name} length")
        length, = _LENGTH.unpack_from(data, position)
        position += 4
        if not 0 <= length <= MAX_ARRAY_LENGTH:
            raise MocapDecodeError(f"invalid {name} length")
        end = position + 4 * length
        if end > len(data):
            raise MocapDecodeError(f"truncated {name} array")
        arrays[name] = struct.unpack_from(f">{length}f", data, position)
        position = end
    if position + _TRAILER.size != len(data):
        raise MocapDecodeError("truncated trailer or trailing MocapFrame bytes")
    left_gripper, right_gripper, tracking_phase = _TRAILER.unpack_from(data, position)
    return MocapFrame(
        index=header[1],
        body_pos_w=header[2:5],
        body_lin_vel_w=header[5:8],
        body_quat_w=header[8:12],
        body_ang_vel_w=header[12:15],
        **arrays,
        left_gripper_deg=left_gripper,
        right_gripper_deg=right_gripper,
        tracking_phase=tracking_phase,
        received_monotonic_ns=received_monotonic_ns,
    )

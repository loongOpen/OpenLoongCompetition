"""Logical joint metadata and inertial feedback."""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Iterable


UINT64_MAX = (1 << 64) - 1
FLOAT32_MAX = 3.4028234663852886e38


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
class RobotInfo:
    model: str
    joint_names: tuple[str, ...]
    hand_dofs: tuple[int, int] = (6, 6)
    active_ids: tuple[int, ...] = ()
    layout_version: str = "1"
    coordinate_space: str = "virtual_joint"
    gain_space: str = "virtual_joint"
    supported_modes: tuple[str, ...] = ("joint_pd",)
    enable_values: tuple[int, ...] = (0, 1)
    q_lower: tuple[float, ...] = ()
    q_upper: tuple[float, ...] = ()
    dq_max: tuple[float, ...] = ()
    tau_max: tuple[float, ...] = ()
    kp_max: tuple[float, ...] = ()
    kd_max: tuple[float, ...] = ()
    max_torque_max: tuple[float, ...] = ()
    abi_version: int = 1
    backend: str = "unknown"
    stop_action: str = "unknown"
    pd_execution: str = "unknown"
    timestamps: str = "unknown"
    published_sequence_semantics: str = "unknown"

    def __post_init__(self) -> None:
        _text(self.model, "model")
        _text(self.layout_version, "layout_version")
        integer(self.abi_version, "abi_version", minimum=1)
        for field in ("backend", "stop_action", "pd_execution", "timestamps", "published_sequence_semantics"):
            _text(getattr(self, field), field)
        if self.coordinate_space != "virtual_joint" or self.gain_space != "virtual_joint":
            raise JointValidationError("joint control requires virtual_joint coordinates and gains")
        names = tuple(_text(name, "joint name") for name in self.joint_names)
        if not names or len(set(names)) != len(names):
            raise JointValidationError("joint_names must be nonempty and unique")
        object.__setattr__(self, "joint_names", names)
        active = tuple(self.active_ids)
        if not active:
            active = tuple(range(len(names)))
        if len(set(active)) != len(active):
            raise JointValidationError("active_ids must be unique")
        for value in active:
            integer(value, "active joint id", maximum=len(names) - 1)
        object.__setattr__(self, "active_ids", active)
        hands = tuple(self.hand_dofs)
        if len(hands) != 2:
            raise JointValidationError("hand_dofs must contain left and right counts")
        for count in hands:
            integer(count, "hand dofs", maximum=64)
        object.__setattr__(self, "hand_dofs", hands)
        modes = tuple(_text(mode, "mode") for mode in self.supported_modes)
        if not modes or len(set(modes)) != len(modes):
            raise JointValidationError("supported_modes must be nonempty and unique")
        object.__setattr__(self, "supported_modes", modes)
        enables = tuple(self.enable_values)
        if not enables or len(set(enables)) != len(enables):
            raise JointValidationError("enable_values must be nonempty and unique")
        for value in enables:
            integer(value, "enable value", minimum=-1, maximum=2)
        object.__setattr__(self, "enable_values", enables)
        for field in ("q_lower", "q_upper", "dq_max", "tau_max", "kp_max", "kd_max", "max_torque_max"):
            checked = vector(getattr(self, field), field,
                             minimum=None if field.startswith("q_") else 0)
            if checked and len(checked) != self.joint_count:
                raise JointValidationError(f"{field} requires {self.joint_count} values")
            object.__setattr__(self, field, checked)
        if bool(self.q_lower) != bool(self.q_upper):
            raise JointValidationError("q_lower and q_upper must both be provided or both omitted")
        if any(lo > hi for lo, hi in zip(self.q_lower, self.q_upper)):
            raise JointValidationError("joint lower bounds exceed upper bounds")

    @property
    def joint_count(self) -> int:
        return len(self.joint_names)


@dataclass(frozen=True)
class ImuState:
    rpy: tuple[float, ...]
    gyro: tuple[float, ...]
    acc: tuple[float, ...]
    valid: bool = False
    frame: str = "unknown"
    source_tick: int | None = None
    source_age_ms: float | None = None
    timestamp_kind: str = "unknown"

    def __post_init__(self) -> None:
        for field in ("rpy", "gyro", "acc"):
            object.__setattr__(self, field, vector(getattr(self, field), field, size=3))
        if not isinstance(self.valid, bool):
            raise JointValidationError("IMU valid must be bool")
        _text(self.frame, "IMU frame")
        _text(self.timestamp_kind, "timestamp_kind")
        if self.source_tick is not None:
            integer(self.source_tick, "IMU source_tick")
        if self.source_age_ms is not None:
            number(self.source_age_ms, "IMU source_age_ms", minimum=0)

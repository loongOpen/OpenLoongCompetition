"""Transport-independent poses and inverse-kinematics results.

Positions use metres, angles use radians, and quaternions are ``(w, x, y, z)``.
No type in this module sends commands or enables a robot.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Iterable

import numpy as np


class KinematicsError(ValueError):
    """A model, pose, joint layout, or solver argument is invalid."""


def _number(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise KinematicsError(f"{name} must contain finite numbers")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise KinematicsError(f"{name} must contain finite numbers") from error
    if not math.isfinite(result):
        raise KinematicsError(f"{name} must contain finite numbers")
    return result


def _vector(values: Iterable[float], name: str, *, size: int | None = None) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise KinematicsError(f"{name} must be a numeric vector")
    try:
        result = tuple(_number(value, name) for value in values)
    except TypeError as error:
        raise KinematicsError(f"{name} must be a numeric vector") from error
    if size is not None and len(result) != size:
        raise KinematicsError(f"{name} requires {size} values, got {len(result)}")
    return result


def _names(values: Iterable[str], name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise KinematicsError(f"{name} must be a sequence of joint names")
    try:
        result = tuple(values)
    except TypeError as error:
        raise KinematicsError(f"{name} must be a sequence of joint names") from error
    if any(not isinstance(value, str) or not value.strip() for value in result):
        raise KinematicsError(f"{name} must contain nonempty strings")
    if len(set(result)) != len(result):
        raise KinematicsError(f"{name} must contain unique names")
    return result


def _unit_vector(values: tuple[float, ...], name: str) -> tuple[float, ...]:
    """Normalize finite values without overflowing or underflowing the norm."""
    scale = max(abs(value) for value in values)
    if scale == 0.0:
        raise KinematicsError(f"{name} must be nonzero")
    scaled = tuple(value / scale for value in values)
    norm = math.hypot(*scaled)
    return tuple(value / norm for value in scaled)


def _skew(vector: np.ndarray) -> np.ndarray:
    """Return the matrix representing the cross product with vector."""
    x, y, z = vector
    return np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))


def _rpy_matrix(rpy: Iterable[float]) -> np.ndarray:
    roll, pitch, yaw = _vector(rpy, "rpy", size=3)
    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    sy, cy = math.sin(yaw), math.cos(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=float)


def _checked_rotation(value: object, *, orthogonalize: bool = False) -> np.ndarray:
    try:
        rotation = np.array(value, dtype=float, copy=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise KinematicsError("rotation must be a finite 3x3 matrix") from error
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise KinematicsError("rotation must be a finite 3x3 matrix")
    det = float(np.linalg.det(rotation))
    if orthogonalize:
        if not math.isfinite(det) or det <= 1e-6:
            raise KinematicsError("rotation must have a positive determinant to orthogonalize")
        u, _, vh = np.linalg.svd(rotation)
        uv = u @ vh
        return u @ np.diag((1.0, 1.0, 1.0 if float(np.linalg.det(uv)) >= 0.0 else -1.0)) @ vh
    # 1e-5 accommodates float32 SE(3) matrices (~1.2e-7 rounding) while rejecting shears and scaling.
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=1e-5)
            or not math.isclose(det, 1.0, abs_tol=1e-5, rel_tol=1e-5)):
        raise KinematicsError("rotation must be orthonormal with determinant +1")
    return rotation


def _matrix_quaternion(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a rotation without dividing by sin(theta), including at pi."""
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = 2.0 * math.sqrt(max(0.0, 1.0 + trace))
        quaternion = (0.25 * scale,
                      (rotation[2, 1] - rotation[1, 2]) / scale,
                      (rotation[0, 2] - rotation[2, 0]) / scale,
                      (rotation[1, 0] - rotation[0, 1]) / scale)
    else:
        index = int(np.argmax(np.diag(rotation)))
        if index == 0:
            scale = 2.0 * math.sqrt(max(0.0, 1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]))
            quaternion = ((rotation[2, 1] - rotation[1, 2]) / scale, 0.25 * scale,
                          (rotation[0, 1] + rotation[1, 0]) / scale,
                          (rotation[0, 2] + rotation[2, 0]) / scale)
        elif index == 1:
            scale = 2.0 * math.sqrt(max(0.0, 1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]))
            quaternion = ((rotation[0, 2] - rotation[2, 0]) / scale,
                          (rotation[0, 1] + rotation[1, 0]) / scale, 0.25 * scale,
                          (rotation[1, 2] + rotation[2, 1]) / scale)
        else:
            scale = 2.0 * math.sqrt(max(0.0, 1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]))
            quaternion = ((rotation[1, 0] - rotation[0, 1]) / scale,
                          (rotation[0, 2] + rotation[2, 0]) / scale,
                          (rotation[1, 2] + rotation[2, 1]) / scale, 0.25 * scale)
    norm = math.hypot(*quaternion)
    result = tuple(float(value / norm) for value in quaternion)
    # The same rotation has two quaternion representations. Choose the shorter log.
    if result[0] < 0.0:
        result = tuple(-value for value in result)
    return result


def _rotation_vector_unchecked(matrix: np.ndarray) -> np.ndarray:
    """Fast SO(3) logarithm for known-orthonormal 3x3 rotation matrices."""
    w, x, y, z = _matrix_quaternion(matrix)
    vector = np.array((x, y, z), dtype=float)
    sine_half = math.hypot(x, y, z)
    if sine_half < 1e-8:
        return vector * (2.0 + sine_half * sine_half / 3.0)
    angle = 2.0 * math.atan2(sine_half, max(0.0, w))
    return vector * (angle / sine_half)


def _rotation_vector(matrix: object) -> np.ndarray:
    """Return the shortest SO(3) logarithm, stable near zero and pi.

    For a base-frame error use ``_rotation_vector(R_target @ R_current.T)``.
    At exactly pi the two axis signs are equivalent.
    """
    return _rotation_vector_unchecked(_checked_rotation(matrix))


@dataclass(frozen=True)
class Pose:
    """A rigid pose expressed in its reference frame.

    ``position`` is xyz in metres. ``quaternion`` is wxyz and is normalized
    during construction. RPY constructors use ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``.
    """

    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        position = _vector(self.position, "position", size=3)
        quaternion = _vector(self.quaternion, "quaternion", size=4)
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "quaternion", _unit_vector(quaternion, "quaternion"))

    @classmethod
    def from_rpy(cls, position: Iterable[float], rpy: Iterable[float]) -> Pose:
        """Construct from xyz metres and roll/pitch/yaw radians."""
        return cls(_vector(position, "position", size=3), _matrix_quaternion(_rpy_matrix(rpy)))

    @classmethod
    def from_matrix(cls, matrix: object, *, orthogonalize: bool = False) -> Pose:
        """Construct from a finite rigid 4x4 homogeneous transform.

        Float32 rotation rounding is accepted and re-normalized onto SO(3); pass
        ``orthogonalize=True`` to project noisier positive-determinant 3x3 blocks via SVD.
        """
        try:
            transform = np.array(matrix, dtype=float, copy=True)
        except (TypeError, ValueError, OverflowError) as error:
            raise KinematicsError("pose matrix must be a finite 4x4 matrix") from error
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise KinematicsError("pose matrix must be a finite 4x4 matrix")
        if not np.allclose(transform[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6, rtol=0.0):
            raise KinematicsError("pose matrix last row must be [0, 0, 0, 1]")
        rotation = _checked_rotation(transform[:3, :3], orthogonalize=orthogonalize)
        return cls(tuple(transform[:3, 3]), _matrix_quaternion(rotation))

    @property
    def matrix(self) -> np.ndarray:
        """Return a new 4x4 transform; mutating it does not change this pose."""
        w, x, y, z = self.quaternion
        transform = np.eye(4)
        transform[:3, :3] = (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        )
        transform[:3, 3] = self.position
        return transform


@dataclass(frozen=True)
class IKResult:
    """An IK outcome containing only the chain's active joint group.

    Errors measure the original target: Euclidean position error in metres
    and shortest rotation angle in radians. A failed result is diagnostic,
    and cannot be merged into a command layout.
    """

    joint_names: tuple[str, ...]
    q: tuple[float, ...]
    converged: bool
    position_error: float
    orientation_error: float
    iterations: int
    reason: str

    def __post_init__(self) -> None:
        names = _names(self.joint_names, "joint_names")
        object.__setattr__(self, "joint_names", names)
        object.__setattr__(self, "q", _vector(self.q, "q", size=len(names)))
        if not isinstance(self.converged, bool):
            raise KinematicsError("converged must be bool")
        for field in ("position_error", "orientation_error"):
            value = _number(getattr(self, field), field)
            if value < 0.0:
                raise KinematicsError(f"{field} must be nonnegative")
            object.__setattr__(self, field, value)
        if isinstance(self.iterations, (bool, np.bool_)) or not isinstance(self.iterations, Integral) or self.iterations < 0:
            raise KinematicsError("iterations must be a nonnegative integer")
        object.__setattr__(self, "iterations", int(self.iterations))
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise KinematicsError("reason must be a nonempty string")

    def merge_into(self, joint_names: Iterable[str], q: Iterable[float]) -> tuple[float, ...]:
        """Replace this active group in a full named layout, without I/O.

        The caller supplies all other joint positions and remains responsible
        for gains, enables, freshness, and any subsequent command submission.
        """
        if not self.converged:
            raise KinematicsError("cannot merge a nonconverged IK result")
        names = _names(joint_names, "joint_names")
        values = list(_vector(q, "q", size=len(names)))
        lookup = {name: index for index, name in enumerate(names)}
        missing = tuple(name for name in self.joint_names if name not in lookup)
        if missing:
            raise KinematicsError(f"target joint layout is missing IK joints: {', '.join(missing)}")
        for name, value in zip(self.joint_names, self.q):
            values[lookup[name]] = value
        return tuple(values)


def measured_in_bounds(q, lower, upper, *, joint_names=None):
    # Native feedback is float32, including values exactly on a configured bound.
    q = np.asarray(q, dtype=float)
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    outside = np.flatnonzero((q < np.minimum(lo, lo.astype(np.float32))) |
                             (q > np.maximum(hi, hi.astype(np.float32))))
    if outside.size:
        i = int(outside[0])
        label = joint_names[i] if joint_names is not None else "measured seed"
        raise KinematicsError(f"{label}: {q[i]:g} rad outside joint position limits [{lo[i]:g}, {hi[i]:g}] rad")
    return np.clip(q, lo, hi)

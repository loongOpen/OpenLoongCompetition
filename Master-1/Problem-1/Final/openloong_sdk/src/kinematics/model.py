"""Pure URDF serial-chain forward kinematics and geometric Jacobians.

Mesh, inertial, and hardware data are not loaded. Joint motion and the TCP
are defined relative to URDF link origins, never to inertial centres of mass.
"""
from __future__ import annotations

from dataclasses import dataclass
from copy import copy
import math
from pathlib import Path
from typing import Iterable
import xml.etree.ElementTree as ET

import numpy as np

from .types import IKResult, KinematicsError, Pose, _matrix_quaternion, _names, _skew, _unit_vector, _vector


_MOVABLE = frozenset(("revolute", "continuous", "prismatic"))
_SUPPORTED = _MOVABLE | {"fixed"}
_EYE3 = np.eye(3, dtype=float)


def _name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise KinematicsError(f"{label} must be a nonempty string")
    return value


def _one(element: ET.Element, tag: str, *, required: bool = False) -> ET.Element | None:
    matches = element.findall(tag)
    if len(matches) > 1 or (required and not matches):
        raise KinematicsError(f"joint {element.get('name')!r} requires {'exactly' if required else 'at most'} one {tag}")
    return matches[0] if matches else None


def _xml_vector(text: str | None, label: str, default: tuple[float, ...]) -> tuple[float, ...]:
    if text is None:
        return default
    try:
        values = tuple(float(value) for value in text.split())
    except (ValueError, OverflowError) as error:
        raise KinematicsError(f"{label} must contain three finite numbers") from error
    return _vector(values, label, size=3)


def _xml_number(text: str | None, label: str) -> float:
    if text is None:
        raise KinematicsError(f"{label} is required")
    try:
        value = float(text)
    except (ValueError, OverflowError) as error:
        raise KinematicsError(f"{label} must be finite") from error
    if not math.isfinite(value):
        raise KinematicsError(f"{label} must be finite")
    return value


@dataclass(frozen=True)
class _Joint:
    name: str
    parent: str
    child: str
    kind: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    mimic: bool


def _parse_joint(element: ET.Element, links: set[str], joint_suffix: str | None) -> _Joint:
    name = _name(element.get("name"), "joint name")
    if joint_suffix is not None:
        name = _name(name.removesuffix(joint_suffix), f"joint name after removing {joint_suffix!r}")
    kind = _name(element.get("type"), f"joint {name!r} type")
    parent_node = _one(element, "parent", required=True)
    child_node = _one(element, "child", required=True)
    assert parent_node is not None and child_node is not None
    parent = _name(parent_node.get("link"), f"joint {name!r} parent link")
    child = _name(child_node.get("link"), f"joint {name!r} child link")
    if parent not in links or child not in links:
        raise KinematicsError(f"joint {name!r} references a missing link")
    origin_node = _one(element, "origin")
    xyz = _xml_vector(None if origin_node is None else origin_node.get("xyz"), f"joint {name!r} origin xyz", (0.0, 0.0, 0.0))
    rpy = _xml_vector(None if origin_node is None else origin_node.get("rpy"), f"joint {name!r} origin rpy", (0.0, 0.0, 0.0))
    origin = Pose.from_rpy(xyz, rpy).matrix
    axis_node = _one(element, "axis")
    axis = np.array((1.0, 0.0, 0.0))
    if kind in _MOVABLE:
        if axis_node is not None and axis_node.get("xyz") is None:
            raise KinematicsError(f"joint {name!r} axis requires xyz")
        axis_values = _xml_vector(None if axis_node is None else axis_node.get("xyz"), f"joint {name!r} axis", (1.0, 0.0, 0.0))
        axis = np.array(_unit_vector(axis_values, f"joint {name!r} axis"))
    lower, upper = -math.inf, math.inf
    limit = _one(element, "limit")
    if kind in {"revolute", "prismatic"}:
        if limit is None:
            raise KinematicsError(f"joint {name!r} requires finite lower and upper limits")
        lower = _xml_number(limit.get("lower"), f"joint {name!r} lower limit")
        upper = _xml_number(limit.get("upper"), f"joint {name!r} upper limit")
        if lower > upper:
            raise KinematicsError(f"joint {name!r} lower limit exceeds upper limit")
    mimic = _one(element, "mimic") is not None
    return _Joint(name, parent, child, kind, origin, axis, lower, upper, mimic)


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    sine, cosine = math.sin(angle), math.cos(angle)
    return cosine * np.eye(3) + (1.0 - cosine) * np.outer(axis, axis) + sine * _skew(axis)


class _UrdfModel:
    """Parse the shared joint tree and optionally translate URDF names to logical names."""

    def __init__(self, path, *, joint_suffix: str | None = None):
        try:
            resolved_path = Path(path).expanduser().resolve()
            root = ET.parse(resolved_path).getroot()
        except (OSError, TypeError, ValueError, ET.ParseError) as error:
            raise KinematicsError(f"cannot read URDF {path!r}: {error}") from error
        if root.tag != "robot":
            raise KinematicsError("URDF root element must be robot")
        link_names = tuple(_name(node.get("name"), "link name") for node in root.findall("link"))
        if not link_names or len(set(link_names)) != len(link_names):
            raise KinematicsError("URDF link names must be nonempty and unique")
        links = set(link_names)
        joints: dict[str, _Joint] = {}
        by_child: dict[str, _Joint] = {}
        limits = {}
        for node in root.findall("joint"):
            joint = _parse_joint(node, links, joint_suffix)
            if joint.name in joints:
                raise KinematicsError(f"duplicate URDF joint name {joint.name!r}")
            if joint.child in by_child:
                raise KinematicsError(f"link {joint.child!r} has multiple parent joints")
            joints[joint.name] = joint
            by_child[joint.child] = joint
            limits[joint.name] = node.find("limit")
        # Iterative walks avoid recursion limits and reject cycles in any branch.
        finished: set[str] = set()
        for link in links:
            visiting: set[str] = set()
            current = link
            while current not in finished:
                if current in visiting:
                    raise KinematicsError("URDF joint graph contains a cycle")
                visiting.add(current)
                joint = by_child.get(current)
                if joint is None:
                    break
                current = joint.parent
            finished.update(visiting)
        self.path = resolved_path
        self.joint_suffix = joint_suffix
        self.links = links
        self.by_name = joints
        self.by_child = by_child
        self.limits = limits


class KinematicChain:
    """A base-to-end URDF path with a fixed end-link-local TCP transform.

    Joint vectors contain every movable joint on the path, in base-to-end
    order. Revolute/continuous coordinates use radians; prismatic coordinates
    use metres. FK accepts out-of-limit observations; IK validates its seed
    and limits. Active joints select only which coordinates IK may change.

    Structural errors are rejected across the URDF. Unsupported joint types
    and mimic joints are rejected on the selected path; an unrelated floating
    world joint does not prevent using an internal robot chain.
    """

    def __init__(self, path: str | Path | _UrdfModel, *, base_link: str, end_link: str,
                 active_joints: Iterable[str] | None = None,
                 tcp_xyz: Iterable[float] = (0.0, 0.0, 0.0),
                 tcp_rpy: Iterable[float] = (0.0, 0.0, 0.0)) -> None:
        self._base_link = _name(base_link, "base_link")
        self._end_link = _name(end_link, "end_link")
        model = path if isinstance(path, _UrdfModel) else _UrdfModel(path)
        if base_link not in model.links or end_link not in model.links:
            raise KinematicsError("base_link and end_link must exist in the URDF")
        by_child = model.by_child
        path_joints: list[_Joint] = []
        current = end_link
        while current != base_link:
            joint = by_child.get(current)
            if joint is None:
                raise KinematicsError("base_link must be an ancestor of end_link")
            if joint.kind not in _SUPPORTED:
                raise KinematicsError(f"joint {joint.name!r} has unsupported type {joint.kind!r} on the selected chain")
            if joint.mimic:
                raise KinematicsError(f"mimic joint {joint.name!r} is unsupported on the selected chain")
            path_joints.append(joint)
            current = joint.parent
        path_joints.reverse()
        movable = tuple(joint for joint in path_joints if joint.kind in _MOVABLE)
        names = tuple(joint.name for joint in movable)
        active_names = names if active_joints is None else _names(active_joints, "active_joints")
        if active_joints is not None and not active_names:
            raise KinematicsError("active_joints must be a nonempty subset of movable joints")
        if any(name not in names for name in active_names):
            raise KinematicsError("active_joints must be a subset of the chain's movable joints")
        self._urdf_path = model.path
        self._joints = tuple(path_joints)
        self._joint_names = names
        self._active_joint_names = active_names
        self._active_indices = tuple(names.index(name) for name in active_names)
        self._lower_limits = np.array(tuple(joint.lower for joint in movable), dtype=float)
        self._upper_limits = np.array(tuple(joint.upper for joint in movable), dtype=float)
        self._continuous_mask = np.array(tuple(joint.kind == "continuous" for joint in movable), dtype=bool)
        self._prismatic_mask = np.array(tuple(joint.kind == "prismatic" for joint in movable), dtype=bool)
        self._any_prismatic = bool(np.any(self._prismatic_mask))
        # Collapse fixed transforms between movable joints and precompute axis operators.
        steps = []
        pending = np.eye(4, dtype=float)
        for joint in path_joints:
            pending = pending @ joint.origin
            if joint.kind == "fixed":
                continue
            steps.append((
                pending[:3, :3].copy(),
                pending[:3, 3].copy(),
                joint.kind == "prismatic",
                joint.axis.copy(),
                np.outer(joint.axis, joint.axis),
                _skew(joint.axis),
            ))
            pending = np.eye(4, dtype=float)
        self._steps = tuple(steps)
        self._trailing_fixed = pending
        self._tcp = Pose.from_rpy(tcp_xyz, tcp_rpy).matrix
        end = self._trailing_fixed @ self._tcp
        self._end_rt = (end[:3, :3].copy(), end[:3, 3].copy())

    @classmethod
    def from_urdf(cls, path: str | Path, *, base_link: str, end_link: str,
                  active_joints: Iterable[str] | None = None,
                  tcp_xyz: Iterable[float] = (0.0, 0.0, 0.0),
                  tcp_rpy: Iterable[float] = (0.0, 0.0, 0.0)) -> KinematicChain:
        return cls(path, base_link=base_link, end_link=end_link,
                   active_joints=active_joints, tcp_xyz=tcp_xyz, tcp_rpy=tcp_rpy)

    @property
    def urdf_path(self) -> Path:
        return self._urdf_path

    @property
    def base_link(self) -> str:
        return self._base_link

    @property
    def end_link(self) -> str:
        return self._end_link

    @property
    def tcp_position(self) -> tuple[float, ...]:
        """TCP position in the end link frame, in metres."""
        return tuple(self._tcp[:3, 3])

    @property
    def tcp_pose(self) -> Pose:
        """TCP pose in the end link frame."""
        return Pose.from_matrix(self._tcp)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self._joint_names

    @property
    def active_joint_names(self) -> tuple[str, ...]:
        return self._active_joint_names

    @property
    def active_indices(self) -> tuple[int, ...]:
        return self._active_indices

    @property
    def lower_limits(self) -> np.ndarray:
        return self._lower_limits.copy()

    @property
    def upper_limits(self) -> np.ndarray:
        return self._upper_limits.copy()

    def with_tcp(self, tcp: Pose) -> KinematicChain:
        """Return an independent chain using a new end-link-local TCP pose."""
        if not isinstance(tcp, Pose):
            raise KinematicsError("TCP must be a Pose")
        result = copy(self)
        result._tcp = tcp.matrix
        end = result._trailing_fixed @ result._tcp
        result._end_rt = (end[:3, :3].copy(), end[:3, 3].copy())
        return result

    def with_position_limits(self, lower: Iterable[float], upper: Iterable[float]) -> KinematicChain:
        """Return an independent chain with tighter full-chain position bounds.

        A deployment model may impose stricter limits than the URDF. Bounds
        follow ``joint_names`` and may only narrow the existing limits.
        """
        lo = np.array(_vector(lower, "lower limits", size=len(self.joint_names)))
        hi = np.array(_vector(upper, "upper limits", size=len(self.joint_names)))
        if np.any(lo > hi) or np.any(lo < self._lower_limits) or np.any(hi > self._upper_limits):
            raise KinematicsError("position limits must be ordered and may only narrow chain bounds")
        result = copy(self)
        result._lower_limits = lo
        result._upper_limits = hi
        return result

    def _check_q(self, q: Iterable[float]) -> np.ndarray:
        n = len(self._joint_names)
        if isinstance(q, np.ndarray) and q.ndim == 1 and q.size == n and q.dtype.kind in ("f", "i", "u"):
            arr = q.astype(np.float64, copy=False)
            if np.isfinite(arr).all():
                return arr
        return np.asarray(_vector(q, "q", size=n), dtype=np.float64)

    def _forward_rt(self, q_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rot = _EYE3
        pos = np.zeros(3, dtype=float)
        for angle, (r_o, p_o, prismatic, axis, outer, skew) in zip(q_arr, self._steps):
            pos = pos + rot @ p_o
            rot = rot @ r_o
            a = float(angle)
            if prismatic:
                pos = pos + (rot @ axis) * a
            else:
                s, c = math.sin(a), math.cos(a)
                rot = rot @ (c * _EYE3 + (1.0 - c) * outer + s * skew)
        r_end, p_end = self._end_rt
        pos = pos + rot @ p_end
        rot = rot @ r_end
        return rot, pos

    def _jacobian_unchecked(self, q_arr: np.ndarray) -> np.ndarray:
        n = len(self._steps)
        if n == 0:
            return np.zeros((6, 0), dtype=float)
        rot = _EYE3
        pos = np.zeros(3, dtype=float)
        axes = np.empty((n, 3), dtype=float)
        origins = np.empty((n, 3), dtype=float)
        for idx, (angle, (r_o, p_o, prismatic, axis, outer, skew)) in enumerate(zip(q_arr, self._steps)):
            pos = pos + rot @ p_o
            rot = rot @ r_o
            w_axis = rot @ axis
            axes[idx] = w_axis
            origins[idx] = pos
            a = float(angle)
            if prismatic:
                pos = pos + w_axis * a
            else:
                s, c = math.sin(a), math.cos(a)
                rot = rot @ (c * _EYE3 + (1.0 - c) * outer + s * skew)
        _, p_end = self._end_rt
        tcp_pos = pos + rot @ p_end
        if not (np.isfinite(tcp_pos).all() and np.isfinite(axes).all()):
            raise KinematicsError("forward kinematics produced a nonfinite transform")
        jacobian = np.zeros((6, n), dtype=float)
        delta = tcp_pos - origins
        jacobian[0] = axes[:, 1] * delta[:, 2] - axes[:, 2] * delta[:, 1]
        jacobian[1] = axes[:, 2] * delta[:, 0] - axes[:, 0] * delta[:, 2]
        jacobian[2] = axes[:, 0] * delta[:, 1] - axes[:, 1] * delta[:, 0]
        if self._any_prismatic:
            p_mask = self._prismatic_mask
            r_mask = ~p_mask
            jacobian[:3, p_mask] = axes[p_mask].T
            jacobian[3:, r_mask] = axes[r_mask].T
        else:
            jacobian[3:] = axes.T
        return jacobian

    def forward(self, q: Iterable[float]) -> Pose:
        """Return the TCP pose in the base-link frame for a full chain q."""
        rot, pos = self._forward_rt(self._check_q(q))
        if not (np.isfinite(rot).all() and np.isfinite(pos).all()):
            raise KinematicsError("forward kinematics produced a nonfinite transform")
        return Pose((float(pos[0]), float(pos[1]), float(pos[2])), _matrix_quaternion(rot))

    def jacobian(self, q: Iterable[float]) -> np.ndarray:
        """Return a 6xN geometric Jacobian at the TCP, in the base frame.

        Rows 0..2 are linear velocity in m/s and rows 3..5 are spatial angular
        velocity in rad/s for unit joint rates. TCP translation is included.
        """
        return self._jacobian_unchecked(self._check_q(q))

    def inverse(self, target: Pose, seed: Iterable[float], **options: object) -> IKResult:
        """Solve locally without sending commands; see :func:`solve_ik`."""
        from .solver import solve_ik

        return solve_ik(self, target, seed, **options)

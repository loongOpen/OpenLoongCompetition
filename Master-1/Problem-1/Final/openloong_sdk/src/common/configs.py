"""Load and validate robot parameters, URDF kinematics and plan_teleop_wbc settings."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from functools import cached_property
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping

from ..control.types import ARM_JOINT_NAMES, HEAD_JOINT_NAMES, LOGICAL_JOINT_ORDER, integer, number, vector
from ..kinematics.model import KinematicChain, _UrdfModel

__all__ = ["ConfigError", "Configs", "TeleopConfig", "JointLimits"]


class ConfigError(ValueError):
    """A robot configuration is missing, malformed or inconsistent."""


def _object(value: object, label: str, *, required: set[str] | frozenset[str] = frozenset(),
            optional: set[str] | frozenset[str] = frozenset()) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be an object")
    missing, unknown = required - value.keys(), value.keys() - required - optional
    if missing or unknown:
        raise ConfigError(f"{label}: missing fields {sorted(missing)}; unknown fields {sorted(unknown)}")
    return value


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or any(ord(char) < 32 for char in value):
        raise ConfigError(f"{label} must be nonempty text without control characters")
    return value


def _array(value: object, label: str, *, nonempty: bool = True) -> list:
    if not isinstance(value, list) or (nonempty and not value):
        raise ConfigError(f"{label} must be {'a nonempty' if nonempty else 'an'} array")
    return value


def _names(value: object, label: str) -> tuple[str, ...]:
    names = tuple(_text(item, label) for item in _array(value, label))
    if len(set(names)) != len(names):
        raise ConfigError(f"{label} must be unique")
    return names


def _numbers(value: object, label: str, *, size: int | None = None) -> tuple[float, ...]:
    values = _array(value, label, nonempty=False)
    if size is not None and len(values) != size:
        raise ConfigError(f"{label} requires {size} numbers")
    if any(isinstance(item, bool) or not isinstance(item, (float, int)) or not math.isfinite(item)
           for item in values):
        raise ConfigError(f"{label} requires finite numbers")
    return tuple(float(item) for item in values)


def _unique_json(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ConfigError(f"nonfinite JSON constant {value}")


@dataclass(frozen=True)
class TeleopConfig:
    """Host settings for UDP 8006 feedback and UDP 7667 plan_teleop_wbc commands."""

    feedback_port: int
    command_port: int
    plan_key: int
    plan_name: str
    hand_dofs: tuple[int, int]
    arm_send_hz: float
    arm_max_speed_rad_s: float
    head_max_speed_rad_s: float
    head_q_lower: tuple[float, float]
    head_q_upper: tuple[float, float]
    stand_arm_pos: tuple[float, ...]


def _teleop_settings(raw, joint_order, limits: JointLimits):
    if raw is None:
        return None
    _object(
        raw,
        "teleop",
        required={
            "feedback_port", "command_port", "plan_key", "plan_name", "hand_dofs",
            "arm_send_hz", "arm_max_speed_rad_s", "head_max_speed_rad_s",
            "head_q_lower", "head_q_upper", "stand_arm_pos",
        },
    )
    if joint_order != LOGICAL_JOINT_ORDER:
        raise ValueError("teleop requires joint_order to match the native 31-slot body order")
    feedback_port = integer(raw["feedback_port"], "feedback_port", minimum=1, maximum=65535)
    command_port = integer(raw["command_port"], "command_port", minimum=1, maximum=65535)
    if feedback_port == command_port:
        raise ValueError("feedback_port and command_port must be distinct")
    hands = _array(raw["hand_dofs"], "hand_dofs")
    if len(hands) != 2:
        raise ValueError("hand_dofs requires the left and right channel counts")
    hand_dofs = tuple(integer(n, "hand_dofs", maximum=64) for n in hands)
    plan_name = _text(raw["plan_name"], "plan_name")
    if len(plan_name.encode("utf-8")) > 16:
        raise ValueError("plan_name must fit the 16-byte native field")
    arm_send_hz = number(raw["arm_send_hz"], "arm_send_hz")
    arm_max_speed = number(raw["arm_max_speed_rad_s"], "arm_max_speed_rad_s")
    head_max_speed = number(raw["head_max_speed_rad_s"], "head_max_speed_rad_s")
    if min(arm_send_hz, arm_max_speed, head_max_speed) <= 0:
        raise ValueError("teleop send rate and joint speed limits must be positive")
    head_lo = _numbers(raw["head_q_lower"], "head_q_lower", size=len(HEAD_JOINT_NAMES))
    head_hi = _numbers(raw["head_q_upper"], "head_q_upper", size=len(HEAD_JOINT_NAMES))
    slots = {name: idx for idx, name in enumerate(joint_order)}
    for axis, name in enumerate(HEAD_JOINT_NAMES):
        idx = slots[name]
        if head_lo[axis] > head_hi[axis]:
            raise ValueError(f"{name}: head_q_lower exceeds head_q_upper")
        if head_lo[axis] < limits.q_lower[idx] or head_hi[axis] > limits.q_upper[idx]:
            raise ValueError(f"{name}: teleop head limits exceed robot position limits")
    stand_arm_pos = _numbers(raw["stand_arm_pos"], "stand_arm_pos", size=len(ARM_JOINT_NAMES))
    for axis, name in enumerate(ARM_JOINT_NAMES):
        idx = slots[name]
        if not limits.q_lower[idx] <= stand_arm_pos[axis] <= limits.q_upper[idx]:
            raise ValueError(f"{name}: stand_arm_pos outside effective position limits")
    return TeleopConfig(
        feedback_port=feedback_port,
        command_port=command_port,
        plan_key=integer(raw["plan_key"], "plan_key", minimum=-32768, maximum=32767),
        plan_name=plan_name,
        hand_dofs=hand_dofs,
        arm_send_hz=arm_send_hz,
        arm_max_speed_rad_s=arm_max_speed,
        head_max_speed_rad_s=head_max_speed,
        head_q_lower=(head_lo[0], head_lo[1]),
        head_q_upper=(head_hi[0], head_hi[1]),
        stand_arm_pos=stand_arm_pos,
    )


@dataclass(frozen=True)
class JointLimits:
    """Effective position (rad), speed (rad/s) and effort (Nm) limits in joint_order."""

    q_lower: tuple[float, ...]
    q_upper: tuple[float, ...]
    dq_max: tuple[float, ...]
    tau_max: tuple[float, ...]


def _joint_limits(raw, slots, disabled, init_pos, urdf):
    _object(raw, "limits", required={"q_lower", "q_upper", "dq_max"}, optional={"tau_max"})
    lower, upper, speed = (list(_numbers(raw[k], k, size=len(slots)))
                           for k in ("q_lower", "q_upper", "dq_max"))
    overrides = _numbers(raw["tau_max"], "tau_max", size=len(slots)) if "tau_max" in raw else None
    effort = list(overrides) if overrides is not None else [0.] * len(slots)
    for joint in urdf.by_child.values():
        if joint.kind not in {"revolute", "continuous", "prismatic"}:
            if joint.kind == "fixed" and joint.name in slots and joint.name not in disabled:
                raise ConfigError(f"{joint.name}: enabled joint cannot be fixed in the URDF")
            continue
        if joint.name not in slots:
            raise ConfigError(f"URDF movable joint {joint.name!r} is missing from joint_order")
        if joint.kind == "prismatic":
            raise ConfigError(f"{joint.name}: angular parameters require a revolute or continuous joint")
        i = slots[joint.name]
        lower[i] = max(lower[i], joint.lower)
        upper[i] = min(upper[i], joint.upper)
        limits = urdf.limits[joint.name]
        if limits is not None and limits.get("effort") is not None:
            rating = float(limits.get("effort"))
            if not math.isfinite(rating) or rating < 0:
                raise ConfigError(f"{joint.name}: invalid URDF effort")
            effort[i] = rating if overrides is None else min(effort[i], rating)
        if limits is not None and limits.get("velocity") is not None:
            velocity = float(limits.get("velocity"))
            if not math.isfinite(velocity) or velocity < 0:
                raise ConfigError(f"{joint.name}: invalid URDF velocity")
            speed[i] = min(speed[i], velocity)
    for name, i in slots.items():
        if effort[i] < 0:
            raise ConfigError(f"{name}: tau_max cannot be negative")
        if not lower[i] <= init_pos[i] <= upper[i]:
            raise ConfigError(f"{name}: init_pos outside the effective position limits")
        if name in disabled:
            if speed[i] < 0:
                raise ConfigError(f"{name}: dq_max cannot be negative")
            lower[i] = upper[i] = init_pos[i]
            speed[i] = effort[i] = 0.
        elif speed[i] <= 0:
            raise ConfigError(f"{name}: dq_max must be positive")
    return JointLimits(tuple(lower), tuple(upper), tuple(speed), tuple(effort))


def _load_chains(raw, urdf, slots, limits, disabled):
    if not isinstance(raw, dict):
        raise ConfigError("chains must be an object of named endpoints")
    chains = {}
    for name, endpoints in raw.items():
        _text(name, "chain name")
        _object(endpoints, f"chains.{name}", required={"base_link", "end_link"}, optional={"active_joints", "tcp_xyz", "tcp_rpy"})
        chain = KinematicChain(urdf, **endpoints)
        if disabled.intersection(chain.active_joint_names):
            if "active_joints" in endpoints:
                raise ConfigError(f"{name}: active_joints includes a disabled joint")
            active = tuple(j for j in chain.joint_names if j not in disabled)
            if not active:
                raise ConfigError(f"{name}: movement chain contains only disabled joints")
            chain = KinematicChain(urdf, **endpoints, active_joints=active)
        indices = [slots[joint] for joint in chain.joint_names]
        if not indices:
            raise ConfigError(f"chain {name!r} contains no movable joint")
        chains[name] = chain.with_position_limits(
            [limits.q_lower[i] for i in indices], [limits.q_upper[i] for i in indices])
    return MappingProxyType(chains)


@dataclass(frozen=True)
class Configs:
    """One robot's configuration. All joint arrays use joint_order."""

    model: str
    urdf_path: Path
    dt: float
    joint_order: tuple[str, ...]
    disabled_joints: frozenset[str]
    init_pos: tuple[float, ...]
    kp: tuple[float, ...]
    kd: tuple[float, ...]
    limits: JointLimits
    _validated_chains: Mapping[str, KinematicChain] = field(repr=False)
    teleop: TeleopConfig | None = None
    urdf_joint_suffix: str | None = None
    _loaded_urdf: _UrdfModel | None = field(default=None, kw_only=True, repr=False, compare=False)

    @cached_property
    def _urdf_model(self) -> _UrdfModel:
        model = self._loaded_urdf
        if model is not None and model.path == self.urdf_path and model.joint_suffix == self.urdf_joint_suffix:
            return model
        return _UrdfModel(self.urdf_path, joint_suffix=self.urdf_joint_suffix)

    @cached_property
    def active_ids(self) -> tuple[int, ...]:
        """Indices of enabled logical slots in joint_order."""
        return tuple(i for i, name in enumerate(self.joint_order) if name not in self.disabled_joints)

    @cached_property
    def joint_indices(self) -> Mapping[str, int]:
        """Logical joint name to full-body slot, shared by consumers of this configuration."""
        return MappingProxyType({name: i for i, name in enumerate(self.joint_order)})

    @classmethod
    def load(cls, model: str = "linglong2", *, robots_dir: str | Path | None = None) -> Configs:
        """Read configs/robots/<model> locally. robots_dir may select a custom robots directory."""
        if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", model):
            raise ConfigError("model must be a simple directory name")
        if robots_dir is None:
            package = Path(__file__).resolve().parents[1]
            if package.name == "src" and (package.parent / "pyproject.toml").is_file():
                package = package.parent
            robots_dir = package / "configs" / "robots"
        directory = (Path(robots_dir).expanduser() / model).resolve()
        try:
            raw = json.loads((directory / "param.json").read_text(encoding="utf-8"),
                             object_pairs_hook=_unique_json, parse_constant=_invalid_constant)
            _object(raw, "param.json", required={"schema_version", "dt", "joint_order", "disabled_joints",
                                                "init_pos", "kp", "kd", "limits", "chains"},
                    optional={"teleop", "urdf_joint_suffix"})
            if type(raw["schema_version"]) is not int or raw["schema_version"] != 1:
                raise ConfigError("schema_version must be 1")
            dt = number(raw["dt"], "dt")
            if dt <= 0:
                raise ConfigError("dt must be positive")
            joints = _names(raw["joint_order"], "joint_order")
            disabled_list = _array(raw["disabled_joints"], "disabled_joints", nonempty=False)
            disabled = frozenset(_names(disabled_list, "disabled_joints") if disabled_list else ())
            if disabled.difference(joints):
                raise ConfigError("disabled_joints must belong to joint_order")
            init_pos, kp, kd = (_numbers(raw[k], k, size=len(joints)) for k in ("init_pos", "kp", "kd"))
            if min(kp) < 0 or min(kd) < 0:
                raise ConfigError("kp and kd must be nonnegative")
            suffix = _text(raw["urdf_joint_suffix"], "urdf_joint_suffix") if "urdf_joint_suffix" in raw else None
            urdf = _UrdfModel(directory / "robot.urdf", joint_suffix=suffix)
            slots = {name: i for i, name in enumerate(joints)}
            limits = _joint_limits(raw["limits"], slots, disabled, init_pos, urdf)
            chains = _load_chains(raw["chains"], urdf, slots, limits, disabled)
            teleop = _teleop_settings(raw.get("teleop"), joints, limits)
            return cls(model, urdf.path, dt, joints, disabled, init_pos, kp, kd, limits, chains, teleop, suffix,
                       _loaded_urdf=urdf)
        except (OSError, ValueError, OverflowError) as error:
            raise ConfigError(f"cannot load robot configuration {directory}: {error}") from error

    def joint_index(self, name: str) -> int:
        """Look up a joint in the model's parameter arrays."""
        try:
            return self.joint_indices[name]
        except (KeyError, TypeError):
            raise ValueError(f"unknown joint {name!r}") from None

    def _override_array(self, base: tuple[float, ...], updates: Mapping[str | int, float] | Iterable[float] | None,
                        label: str) -> list[float]:
        values = list(base)
        if updates is None:
            return values
        if isinstance(updates, Mapping):
            for key, raw in updates.items():
                if isinstance(key, str):
                    if key not in self.joint_indices:
                        raise ConfigError(f"{label}: unknown joint {key!r}")
                    idx = self.joint_indices[key]
                else:
                    idx = integer(key, f"{label} index", maximum=len(values) - 1)
                if self.joint_order[idx] in self.disabled_joints:
                    raise ConfigError(f"{label}: cannot override disabled joint {self.joint_order[idx]!r}")
                values[idx] = number(raw, f"{label}[{self.joint_order[idx]}]")
            return values
        parsed = list(vector(updates, label, size=len(values)))
        for idx, name in enumerate(self.joint_order):
            if name in self.disabled_joints and parsed[idx] != base[idx]:
                raise ConfigError(f"{label}: cannot change disabled joint {name!r}")
        return parsed

    def with_limits(
        self,
        *,
        q_lower: Mapping[str | int, float] | Iterable[float] | None = None,
        q_upper: Mapping[str | int, float] | Iterable[float] | None = None,
        dq_max: Mapping[str | int, float] | Iterable[float] | None = None,
        tau_max: Mapping[str | int, float] | Iterable[float] | None = None,
    ) -> Configs:
        """Return a new Configs with narrower joint position, velocity or effort limits."""
        lower = self._override_array(self.limits.q_lower, q_lower, "q_lower")
        upper = self._override_array(self.limits.q_upper, q_upper, "q_upper")
        speed = self._override_array(self.limits.dq_max, dq_max, "dq_max")
        effort = self._override_array(self.limits.tau_max, tau_max, "tau_max")
        init = list(self.init_pos)
        for i, name in enumerate(self.joint_order):
            if name in self.disabled_joints:
                continue
            if lower[i] > upper[i]:
                raise ConfigError(f"{name}: q_lower ({lower[i]:g}) exceeds q_upper ({upper[i]:g})")
            if lower[i] < self.limits.q_lower[i] or upper[i] > self.limits.q_upper[i]:
                raise ConfigError(f"{name}: with_limits may only narrow existing position bounds")
            if speed[i] <= 0 or speed[i] > self.limits.dq_max[i]:
                raise ConfigError(f"{name}: dq_max must be positive and within existing limits")
            if effort[i] < 0 or effort[i] > self.limits.tau_max[i]:
                raise ConfigError(f"{name}: tau_max must be nonnegative and within existing limits")
            init[i] = min(upper[i], max(lower[i], init[i]))
        new_limits = JointLimits(tuple(lower), tuple(upper), tuple(speed), tuple(effort))
        slots = self.joint_indices
        chains = {
            cname: chain.with_position_limits(
                [new_limits.q_lower[slots[j]] for j in chain.joint_names],
                [new_limits.q_upper[slots[j]] for j in chain.joint_names],
            )
            for cname, chain in self._validated_chains.items()
        }
        return replace(
            self,
            init_pos=tuple(init),
            limits=new_limits,
            _validated_chains=MappingProxyType(chains),
            _loaded_urdf=self._urdf_model,
        )

    def with_chain(
        self,
        name: str,
        *,
        base_link: str,
        end_link: str,
        active_joints: Iterable[str] | None = None,
        tcp_xyz: Iterable[float] = (0.0, 0.0, 0.0),
        tcp_rpy: Iterable[float] = (0.0, 0.0, 0.0),
    ) -> Configs:
        """Return a new Configs adding or replacing one validated kinematic chain."""
        _text(name, "chain name")
        endpoints: dict[str, object] = {
            "base_link": base_link,
            "end_link": end_link,
            "tcp_xyz": list(tcp_xyz),
            "tcp_rpy": list(tcp_rpy),
        }
        if active_joints is not None:
            endpoints["active_joints"] = list(active_joints)
        try:
            added = _load_chains({name: endpoints}, self._urdf_model, self.joint_indices,
                                 self.limits, self.disabled_joints)
        except ValueError as error:
            raise ConfigError(f"cannot configure chain {name!r}: {error}") from error
        merged = dict(self._validated_chains)
        merged[name] = added[name]
        return replace(self, _validated_chains=MappingProxyType(merged), _loaded_urdf=self._urdf_model)

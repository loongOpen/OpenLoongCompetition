"""Read-only robot layout and URDF package loading.

Strict, read-only model packages use JSON schema version 1.

An artifact digest identifies bytes, not a robot's physical identity or safety.
External artifact paths are read in place; loading never edits configuration,
loads native libraries, contacts hardware, or opens a control backend.
"""
from __future__ import annotations

import configparser
from dataclasses import dataclass, fields
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from types import MappingProxyType
from typing import Mapping
import xml.etree.ElementTree as ET


from openloong.control.types import JointValidationError, RobotInfo
from openloong.kinematics import KinematicChain, KinematicsError

__all__ = [
    "ModelPackage", "ModelPackageError", "ArtifactReference", "ArtifactValidation",
    "ChainGroup", "JointUnits", "SensorDeclaration", "layout_fingerprint",
    "ModelLayout", "load_model_layout", "robot_directory",
]


class ModelPackageError(ValueError):
    """A descriptor, pinned artifact, or observed layout did not match."""


def robot_directory(name: str) -> Path:
    """Find authoritative checkout resources or the wheel's generated copy.

    Installed resources are ordinary files under the existing ``openloong``
    package. Source checkouts always use ``robot/<name>`` directly.
    """
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ModelPackageError("robot name must be a simple directory name")
    package = Path(__file__).resolve().parent
    # The checkout deliberately maps src/ to the installed openloong package.
    # Restrict checkout discovery to that layout: an installed package must not
    # accidentally consume an unrelated robot/ directory beside site-packages.
    checkout = package.name == "src" and (package.parent / "pyproject.toml").is_file()
    root = package.parent / "robot" if checkout else package / "_robots"
    path = root / name
    if path.is_dir() and any((path / file).is_file() for file in ("model.json", "layout.json")):
        return path
    raise ModelPackageError(f"robot resources are unavailable for {name!r}")


_LIMITS = ("q_lower", "q_upper", "dq_max", "tau_max", "kp_max", "kd_max", "max_torque_max")
_LAYOUT = ("joint_names", "active_ids", "hand_dofs", "layout_version",
           "coordinate_space", "gain_space", "supported_modes", "enable_values",
           "abi_version") + _LIMITS
_INFO_FIELDS = frozenset(field.name for field in fields(RobotInfo))


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def layout_fingerprint(info: RobotInfo) -> str:
    """SHA256 of the ordered joint contract, excluding backend observations.

    Revision, model name, files, sensors, and timing metadata are deliberately
    separate. A fingerprint is a compatibility check, never authentication.
    """
    if not isinstance(info, RobotInfo):
        raise ModelPackageError("layout_fingerprint requires RobotInfo")
    return _digest(_layout_contract(info))


def _layout_contract(info: RobotInfo) -> dict:
    # The joint ABI carries float32 limits. Canonicalize through that exact
    # representation so JSON 0.1 and the native float32 value have one digest.
    # Never use a broad numeric tolerance to accept different robot bounds.
    result = {name: getattr(info, name) for name in _LAYOUT}
    for name in _LIMITS:
        result[name] = tuple(struct.unpack("!f", struct.pack("!f", value))[0]
                             for value in getattr(info, name))
    return result


def _object(value: object, label: str, *, required: set[str] | frozenset[str] = frozenset(),
            optional: set[str] | frozenset[str] = frozenset()) -> dict:
    if not isinstance(value, dict):
        raise ModelPackageError(f"{label} must be an object")
    missing, unknown = required - value.keys(), value.keys() - required - optional
    if missing or unknown:
        raise ModelPackageError(f"{label}: missing fields {sorted(missing)}; unknown fields {sorted(unknown)}")
    return value


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or any(ord(char) < 32 for char in value):
        raise ModelPackageError(f"{label} must be nonempty text without control characters")
    return value


def _array(value: object, label: str, *, nonempty: bool = True) -> list:
    if not isinstance(value, list) or (nonempty and not value):
        raise ModelPackageError(f"{label} must be {'a nonempty' if nonempty else 'an'} array")
    return value


def _names(value: object, label: str) -> tuple[str, ...]:
    names = tuple(_text(item, label) for item in _array(value, label))
    if len(set(names)) != len(names):
        raise ModelPackageError(f"{label} must be unique")
    return names


def _numbers(value: object, label: str, *, size: int | None = None) -> tuple[float, ...]:
    values = _array(value, label, nonempty=False)
    if size is not None and len(values) != size:
        raise ModelPackageError(f"{label} requires {size} numbers")
    if any(isinstance(item, bool) or not isinstance(item, (float, int)) or not math.isfinite(item)
           for item in values):
        raise ModelPackageError(f"{label} requires finite numbers")
    return tuple(float(item) for item in values)


def _unique_json(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ModelPackageError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ModelPackageError(f"nonfinite JSON constant {value}")


@dataclass(frozen=True)
class ArtifactReference:
    kind: str
    path: Path
    sha256: str


@dataclass(frozen=True)
class ArtifactValidation:
    name: str
    path: Path
    sha256: str


@dataclass(frozen=True)
class JointUnits:
    name: str
    position: str
    velocity: str
    effort: str
    kp: str
    kd: str


@dataclass(frozen=True)
class ChainGroup:
    joint_names: tuple[str, ...]
    base_link: str
    end_link: str
    tcp_xyz: tuple[float, ...]
    tcp_rpy: tuple[float, ...]


@dataclass(frozen=True)
class SensorDeclaration:
    """Package declaration, separate from a live state's validity/freshness.

    ``mock`` means synthetic data; ``declared`` means an unverified capability;
    ``unavailable`` means this package exposes no such sensor.
    """
    kind: str
    availability: str
    frame: str
    units: tuple[str, ...]


def _validate_artifact_digests(artifacts: Mapping[str, ArtifactReference]) -> tuple[ArtifactValidation, ...]:
    results = []
    for name, artifact in artifacts.items():
        try:
            with artifact.path.open("rb") as source:
                digest = hashlib.sha256()
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            actual = digest.hexdigest()
        except OSError as error:
            raise ModelPackageError(f"cannot read artifact {name!r}: {error}") from error
        if actual != artifact.sha256:
            raise ModelPackageError(f"SHA256 mismatch for artifact {name!r}")
        results.append(ArtifactValidation(name, artifact.path, actual))
    return tuple(results)


@dataclass(frozen=True)
class ModelPackage:
    descriptor_path: Path
    model: str
    revision: str
    info: RobotInfo
    joint_units: tuple[JointUnits, ...]
    artifacts: Mapping[str, ArtifactReference]
    groups: Mapping[str, ChainGroup]
    sensors: Mapping[str, SensorDeclaration]
    configuration_fingerprint: str

    @property
    def layout_fingerprint(self) -> str:
        return layout_fingerprint(self.info)

    @property
    def urdf_path(self) -> Path:
        return self.artifact_path("urdf")

    @property
    def profile_path(self) -> Path:
        """Pinned native profile; absent profiles raise ModelPackageError."""
        return self.artifact_path("profile")

    def artifact_path(self, name: str) -> Path:
        try:
            return self.artifacts[name].path
        except (KeyError, TypeError) as error:
            raise ModelPackageError(f"package has no artifact {name!r}") from error

    @classmethod
    def load(cls, path: str | Path) -> ModelPackage:
        """Parse and validate a JSON descriptor and all of its pinned files."""
        try:
            descriptor = Path(path).expanduser().resolve()
            if descriptor.is_dir():
                descriptor = descriptor / "model.json"
            raw = json.loads(descriptor.read_text(encoding="utf-8"), object_pairs_hook=_unique_json,
                             parse_constant=_invalid_constant)
            return cls._from_json(descriptor, raw)
        except ModelPackageError:
            raise
        except (OSError, TypeError, ValueError, OverflowError, RecursionError) as error:
            raise ModelPackageError(f"cannot load model package {path!r}: {error}") from error

    @classmethod
    def _from_json(cls, descriptor: Path, raw: object) -> ModelPackage:
        data = _object(raw, "package", required={"schema_version", "model", "revision", "info",
                       "units", "artifacts", "groups", "sensors"})
        if type(data["schema_version"]) is not int or data["schema_version"] != 1:
            raise ModelPackageError("schema_version must be integer 1")
        model, revision = _text(data["model"], "model"), _text(data["revision"], "revision")
        info_data = _object(data["info"], "info", required=frozenset(_LAYOUT) | {"model"},
                            optional=_INFO_FIELDS - frozenset(_LAYOUT) - {"model"})
        for field in ("joint_names", "active_ids", "hand_dofs", "supported_modes", "enable_values") + _LIMITS:
            _array(info_data[field], f"info.{field}")
        try:
            info = RobotInfo(**info_data)
        except (TypeError, JointValidationError) as error:
            raise ModelPackageError(f"invalid info: {error}") from error
        if info.model != model:
            raise ModelPackageError("info.model must match package model")
        if any(len(getattr(info, field)) != info.joint_count for field in _LIMITS):
            raise ModelPackageError("all joint limits must be complete finite vectors")
        unit_data = _object(data["units"], "units", required={"length", "joints"})
        if unit_data["length"] != "m":
            raise ModelPackageError("units.length must be m (metres)")
        units = []
        for row in _array(unit_data["joints"], "units.joints"):
            row = _object(row, "joint units", required={"name", "position", "velocity", "effort", "kp", "kd"})
            item = JointUnits(**{key: _text(value, f"joint units.{key}") for key, value in row.items()})
            expected = {"rad": ("rad/s", "Nm", "Nm/rad", "Nm*s/rad"),
                        "m": ("m/s", "N", "N/m", "N*s/m")}
            if item.position not in expected or (item.velocity, item.effort, item.kp, item.kd) != expected[item.position]:
                raise ModelPackageError("joint units must explicitly use SI radians/Nm or metres/N")
            units.append(item)
        if tuple(item.name for item in units) != info.joint_names:
            raise ModelPackageError("units.joints must follow info.joint_names exactly")
        artifact_data = _object(data["artifacts"], "artifacts", required={"urdf"},
                                optional=set(data["artifacts"]) - {"urdf"} if isinstance(data["artifacts"], dict) else set())
        artifacts = {}
        for name, row in artifact_data.items():
            _text(name, "artifact name")
            row = _object(row, f"artifact {name}", required={"kind", "path", "sha256"})
            if row["kind"] not in ("urdf", "profile", "config", "mapping", "library"):
                raise ModelPackageError(f"artifact {name!r} has unsupported kind")
            if not isinstance(row["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
                raise ModelPackageError(f"artifact {name!r} requires a lowercase SHA256 digest")
            path = Path(_text(row["path"], f"artifact {name} path")).expanduser()
            if not path.is_absolute():
                path = descriptor.parent / path
            artifacts[name] = ArtifactReference(row["kind"], path.resolve(), row["sha256"])
        if artifacts["urdf"].kind != "urdf" or ("profile" in artifacts and artifacts["profile"].kind != "profile"):
            raise ModelPackageError("urdf/profile artifact names must have matching kinds")
        groups = {}
        group_data = data["groups"]
        if not isinstance(group_data, dict) or not group_data:
            raise ModelPackageError("groups must be a nonempty object")
        active = {info.joint_names[index] for index in info.active_ids}
        for name, row in group_data.items():
            _text(name, "group name")
            row = _object(row, f"group {name}", required={"joint_names", "base_link", "end_link", "tcp"})
            names = _names(row["joint_names"], f"group {name} joint_names")
            if not set(names) <= active:
                raise ModelPackageError(f"group {name!r} must select active layout joints")
            tcp = _object(row["tcp"], f"group {name} tcp", required={"xyz", "rpy"})
            groups[name] = ChainGroup(names, _text(row["base_link"], "base_link"),
                _text(row["end_link"], "end_link"), _numbers(tcp["xyz"], "tcp.xyz", size=3),
                _numbers(tcp["rpy"], "tcp.rpy", size=3))
        if not isinstance(data["sensors"], dict):
            raise ModelPackageError("sensors must be an object")
        sensors = {}
        for name, row in data["sensors"].items():
            _text(name, "sensor name")
            row = _object(row, f"sensor {name}", required={"kind", "availability", "frame", "units"})
            if row["availability"] not in ("mock", "declared", "unavailable"):
                raise ModelPackageError("sensor availability must be mock, declared, or unavailable")
            sensors[name] = SensorDeclaration(_text(row["kind"], "sensor kind"), row["availability"],
                _text(row["frame"], "sensor frame"), tuple(_text(unit, "sensor unit") for unit in
                    _array(row["units"], "sensor units", nonempty=False)))
        package = cls(descriptor, model, revision, info, tuple(units), MappingProxyType(artifacts),
                      MappingProxyType(groups), MappingProxyType(sensors), _digest(data))
        package.validate_artifacts()
        return package

    def validate_info(self, actual: RobotInfo) -> None:
        """Check the model and full ordered contract, excluding runtime metadata."""
        if not isinstance(actual, RobotInfo):
            raise ModelPackageError("observed info must be RobotInfo")
        expected_contract, actual_contract = _layout_contract(self.info), _layout_contract(actual)
        mismatches = (["model"] if self.model != actual.model else []) + [
            name for name in _LAYOUT if expected_contract[name] != actual_contract[name]]
        if mismatches:
            raise ModelPackageError("model package does not match observed info: " + ", ".join(mismatches))

    def _validate_digests(self) -> tuple[ArtifactValidation, ...]:
        return _validate_artifact_digests(self.artifacts)

    def _make_chain(self, name: str) -> KinematicChain:
        try:
            group = self.groups[name]
        except (KeyError, TypeError) as error:
            raise ModelPackageError(f"unknown group {name!r}") from error
        try:
            chain = KinematicChain.from_urdf(self.urdf_path, base_link=group.base_link,
                end_link=group.end_link, active_joints=group.joint_names,
                tcp_xyz=group.tcp_xyz, tcp_rpy=group.tcp_rpy)
        except KinematicsError as error:
            raise ModelPackageError(f"invalid group {name!r}: {error}") from error
        if not set(chain.joint_names) <= set(self.info.joint_names):
            raise ModelPackageError(f"group {name!r} chain contains joints outside the layout")
        selected = tuple(joint for joint in chain.joint_names if joint in group.joint_names)
        if selected != group.joint_names:
            raise ModelPackageError(f"group {name!r} joints must follow chain order")
        indices = tuple(self.info.joint_names.index(joint) for joint in chain.joint_names)
        try:
            return chain.with_position_limits(tuple(self.info.q_lower[i] for i in indices),
                                              tuple(self.info.q_upper[i] for i in indices))
        except KinematicsError as error:
            raise ModelPackageError(f"invalid group {name!r} limits: {error}") from error

    def _validate_urdf(self) -> None:
        try:
            root = ET.parse(self.urdf_path).getroot()
            if root.tag != "robot":
                raise ModelPackageError("URDF root element must be robot")
            joints = {node.get("name"): node for node in root.findall("joint")}
            for index, units in enumerate(self.joint_units):
                joint = joints.get(units.name)
                if joint is None:
                    raise ModelPackageError(f"URDF is missing layout joint {units.name!r}")
                kind = joint.get("type")
                expected = {"rad": {"revolute", "continuous"}, "m": {"prismatic"}}
                if kind not in expected[units.position]:
                    raise ModelPackageError(f"URDF joint {units.name!r} type disagrees with SI units")
                limit = joint.find("limit")
                if kind != "continuous":
                    if limit is None:
                        raise ModelPackageError(f"URDF joint {units.name!r} requires limits")
                    lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
                    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
                        raise ModelPackageError("URDF position limits must be finite and ordered")
                    if self.info.q_lower[index] < lower or self.info.q_upper[index] > upper:
                        raise ModelPackageError(f"layout position limits exceed URDF joint {units.name!r}")
                if limit is not None:
                    for field, attribute in (("dq_max", "velocity"), ("tau_max", "effort")):
                        if attribute in limit.attrib:
                            bound = float(limit.attrib[attribute])
                            if not math.isfinite(bound) or bound < 0 or getattr(self.info, field)[index] > bound:
                                raise ModelPackageError(f"layout {field} exceeds URDF joint {units.name!r}")
            for name in self.groups:
                self._make_chain(name)
        except ModelPackageError:
            raise
        except (OSError, ET.ParseError, ValueError, KeyError, OverflowError) as error:
            raise ModelPackageError(f"invalid URDF artifact: {error}") from error

    def _validate_profile(self) -> None:
        if "profile" not in self.artifacts:
            return
        config = configparser.ConfigParser(interpolation=None, strict=True)
        try:
            with self.profile_path.open(encoding="utf-8") as source:
                config.read_file(source)
            def split(section: str, key: str) -> list[str]:
                return [item.strip() for item in config.get(section, key).split(",")]
            metadata = {"model": config.get("robot", "model"),
                        "layout_version": config.get("robot", "layout_version"),
                        "joint_names": split("robot", "joint_names"),
                        "hand_dofs": tuple(int(item) for item in split("robot", "hand_dofs")),
                        "active_ids": tuple(int(item) for item in split("robot", "active_ids"))}
            if config.getint("robot", "joint_count") != self.info.joint_count:
                raise ModelPackageError("profile joint_count does not match package")
            for field in _LIMITS:
                values = tuple(float(item) for item in split("limits", field))
                metadata[field] = values * self.info.joint_count if len(values) == 1 else values
            self.validate_info(RobotInfo(**metadata))
            # ABI 1 profiles expose exactly this mode/enable/space contract.
            if self.info.abi_version != 1 or self.info.supported_modes != ("joint_pd",) or self.info.enable_values != (0, 1):
                raise ModelPackageError("native ABI 1 profile requires joint_pd and enable values 0,1")
        except ModelPackageError:
            raise
        except (OSError, ValueError, configparser.Error, JointValidationError) as error:
            raise ModelPackageError(f"invalid native profile artifact: {error}") from error

    def validate_artifacts(self) -> tuple[ArtifactValidation, ...]:
        """Verify pinned bytes, named URDF groups/limits, and native profile layout."""
        results = self._validate_digests()
        self._validate_urdf()
        self._validate_profile()
        return results

    def chain(self, group: str) -> KinematicChain:
        """Return independent pure kinematics after checking pinned files again."""
        self.validate_artifacts()
        return self._make_chain(group)


@dataclass(frozen=True)
class ModelLayout:
    """Logical joint layout, URDF-mirrored position bounds and control settings.

    Artifact hashes verify supplied bytes. They do not assert that all logical
    slots are URDF joints, that meshes are present, or that a robot is calibrated.
    """
    descriptor_path: Path
    model: str
    revision: str
    scope: str
    info: RobotInfo
    groups: Mapping[str, tuple[str, ...]]
    artifacts: Mapping[str, ArtifactReference]
    control: Mapping[str, float]

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self.info.joint_names

    @property
    def layout_version(self) -> str:
        return self.info.layout_version

    @property
    def hand_dofs(self) -> tuple[int, int]:
        return self.info.hand_dofs

    @property
    def joint_count(self) -> int:
        return self.info.joint_count

    @property
    def active_ids(self) -> tuple[int, ...]:
        return self.info.active_ids

    @property
    def default_bounds(self) -> Mapping[str, tuple[float, ...]]:
        return MappingProxyType({key: getattr(self.info, key) for key in _LIMITS})

    @property
    def profile_path(self) -> Path:
        """Return the explicitly pinned profile in a legacy layout."""
        try:
            return self.artifacts["profile"].path
        except KeyError as error:
            raise ModelPackageError("layout has no profile artifact") from error

    @property
    def urdf_path(self) -> Path:
        return self.artifacts["urdf"].path

    def validate_artifacts(self) -> tuple[ArtifactValidation, ...]:
        """Recheck pinned file bytes; no physical or URDF layout claim is made."""
        return _validate_artifact_digests(self.artifacts)


def _layout_from_json(descriptor: Path, raw: object) -> ModelLayout:
    data = _object(raw, "logical layout", required={
        "format", "model", "revision", "scope", "layout_version", "joint_names",
        "active_ids", "hand_dofs", "groups", "artifacts", "provenance"},
        optional={"limits", "profile_template", "control"})
    if data["format"] not in ("openloong-logical-layout-v1", "openloong-logical-layout-v2"):
        raise ModelPackageError("unknown logical layout format")
    legacy = data["format"] == "openloong-logical-layout-v1"
    names = _names(data["joint_names"], "joint_names")
    metadata = {"model": _text(data["model"], "model"), "joint_names": names,
                "layout_version": _text(data["layout_version"], "layout_version"),
                "active_ids": _array(data["active_ids"], "active_ids"),
                "hand_dofs": _array(data["hand_dofs"], "hand_dofs")}
    groups = {}
    if not isinstance(data["groups"], dict) or not data["groups"]:
        raise ModelPackageError("groups must be a nonempty object")
    for name, selection in data["groups"].items():
        _text(name, "group name")
        selected = _names(selection, f"group {name}")
        if not set(selected) <= set(names):
            raise ModelPackageError(f"group {name!r} contains unknown joints")
        groups[name] = selected
    references = _object(data["artifacts"], "artifacts", required={"urdf", "profile"} if legacy else {"urdf"})
    artifacts = {}
    for name, row in references.items():
        row = _object(row, f"artifact {name}", required={"kind", "path", "sha256"})
        if row["kind"] != name:
            raise ModelPackageError(f"artifact {name!r} must have matching kind")
        if not isinstance(row["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ModelPackageError(f"artifact {name!r} requires a lowercase SHA256 digest")
        path = Path(_text(row["path"], f"artifact {name} path")).expanduser()
        if not path.is_absolute():
            path = descriptor.parent / path
        artifacts[name] = ArtifactReference(name, path.resolve(), row["sha256"])
    provenance = data["provenance"]
    if not isinstance(provenance, dict) or not provenance:
        raise ModelPackageError("provenance must be a nonempty object")
    for key, value in provenance.items():
        _text(key, "provenance key")
        _text(value, f"provenance {key}")
    _validate_artifact_digests(artifacts)
    if legacy:
        config = configparser.ConfigParser(interpolation=None, strict=True)
        with artifacts["profile"].path.open(encoding="utf-8") as source:
            config.read_file(source)
        expected = {"model": metadata["model"], "layout_version": metadata["layout_version"],
                    "joint_count": str(len(names)), "joint_names": ",".join(names),
                    "hand_dofs": ",".join(map(str, metadata["hand_dofs"])),
                    "active_ids": ",".join(map(str, metadata["active_ids"]))}
        for key, value in expected.items():
            if config.get("robot", key) != value:
                raise ModelPackageError(f"native profile {key} does not match logical layout")
        limits = {key: [float(item) for item in config.get("limits", key).split(",")] for key in _LIMITS}
        limits = {key: values * len(names) if len(values) == 1 else values for key, values in limits.items()}
    else:
        limits = _object(data.get("limits"), "limits", required=set(_LIMITS))
    checked = {key: _numbers(limits[key], f"limits.{key}", size=len(names)) for key in _LIMITS}
    info = RobotInfo(**metadata, **checked)
    for name, selected in groups.items():
        if not set(selected) <= {names[index] for index in info.active_ids}:
            raise ModelPackageError(f"group {name!r} contains inactive joints")
    control_data = _object(data.get("control", {}), "control",
                           optional={"arm_max_speed_rad_s", "arm_send_hz"})
    control = {}
    for key, value in control_data.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ModelPackageError(f"control.{key} must be a positive finite number")
        control[key] = float(value)
    return ModelLayout(descriptor, info.model, _text(data["revision"], "revision"),
        _text(data["scope"], "scope"), info, MappingProxyType(groups), MappingProxyType(artifacts),
        MappingProxyType(control))


def load_model_layout(name_or_path: str | Path) -> ModelLayout:
    """Load logical joint order, groups, and bounds from a model descriptor.

    A simple name resolves under ``robot/`` in a checkout or the wheel's private
    resource directory. Explicit files/directories may reference external files.
    Loading is read-only and never opens a backend.
    """
    try:
        path = Path(name_or_path).expanduser()
        if isinstance(name_or_path, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name_or_path):
            path = robot_directory(name_or_path)
        if path.is_dir():
            path = path / "layout.json"
        path = path.resolve()
        raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json,
                         parse_constant=_invalid_constant)
        return _layout_from_json(path, raw)
    except ModelPackageError:
        raise
    except (OSError, TypeError, ValueError, OverflowError, RecursionError, configparser.Error) as error:
        raise ModelPackageError(f"cannot load logical layout {name_or_path!r}: {error}") from error

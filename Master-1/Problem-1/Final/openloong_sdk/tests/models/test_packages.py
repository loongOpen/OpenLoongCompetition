"""Model identity, artifact integrity, and transport-free chain contracts."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import struct
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from openloong.config import ModelPackage, ModelPackageError, layout_fingerprint
from openloong.kinematics import KinematicsError


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/robots"


def copied_package(tmp_path, name="mock10"):
    source = (FIXTURES / name)
    target = tmp_path / name
    shutil.copytree(source, target)
    path = target / "model.json"
    return path, json.loads(path.read_text(encoding="utf-8"))


def write_manifest(path, payload):
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def artifact_path(path, payload, name):
    return path.parent / payload["artifacts"][name]["path"]


def repin(path, payload, name):
    payload["artifacts"][name]["sha256"] = hashlib.sha256(
        artifact_path(path, payload, name).read_bytes()
    ).hexdigest()
    write_manifest(path, payload)


@pytest.mark.parametrize("name,count,hands", [("mock6", 6, (2, 2)), ("mock10", 10, (3, 3))])
def test_fixture_packages_are_distinct_complete_mock_layouts(name, count, hands):
    package = ModelPackage.load(FIXTURES / name)
    assert package.descriptor_path.parent == (FIXTURES / name)
    assert package.profile_path.parent == package.descriptor_path.parent / "profiles"
    assert package.profile_path.name == "mock.ini"
    assert package.info.model == package.model
    assert package.info.joint_count == count
    assert package.info.hand_dofs == hands
    assert package.info.backend == "mock"
    assert package.info.supported_modes == ("joint_pd",)
    assert len(package.layout_fingerprint) == 64
    assert len(package.configuration_fingerprint) == 64
    assert package.layout_fingerprint != package.configuration_fingerprint
    assert package.validate_artifacts()
    package.validate_info(package.info)
    assert {"left_arm", "right_arm", "left_leg", "right_leg"} <= set(package.groups)
    for field in ("q_lower", "q_upper", "dq_max", "tau_max", "kp_max", "kd_max", "max_torque_max"):
        assert len(getattr(package.info, field)) == count
        assert np.isfinite(getattr(package.info, field)).all()


def test_different_layouts_cannot_be_used_as_each_other():
    first, second = ModelPackage.load(FIXTURES / "mock6"), ModelPackage.load(FIXTURES / "mock10")
    assert first.model != second.model
    assert first.layout_fingerprint != second.layout_fingerprint
    with pytest.raises(ModelPackageError):
        first.validate_info(second.info)


def test_canonical_fingerprints_ignore_json_key_order_and_separate_revision(tmp_path):
    path, payload = copied_package(tmp_path)
    first = ModelPackage.load(path)
    # Changing JSON formatting and object-key order does not change semantics.
    path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    reordered = ModelPackage.load(path.parent)
    assert reordered.layout_fingerprint == first.layout_fingerprint
    assert reordered.configuration_fingerprint == first.configuration_fingerprint
    payload["revision"] += "-repack"
    write_manifest(path, payload)
    revised = ModelPackage.load(path)
    assert revised.layout_fingerprint == first.layout_fingerprint
    assert revised.configuration_fingerprint != first.configuration_fingerprint


def test_repinning_configuration_changes_only_configuration_fingerprint(tmp_path):
    path, payload = copied_package(tmp_path)
    first = ModelPackage.load(path)
    profile = artifact_path(path, payload, "profile")
    profile.write_bytes(profile.read_bytes() + b"\n; packaging comment\n")
    repin(path, payload, "profile")
    second = ModelPackage.load(path)
    assert second.layout_fingerprint == first.layout_fingerprint
    assert second.configuration_fingerprint != first.configuration_fingerprint


@pytest.mark.parametrize("field", [
    "q_lower", "q_upper", "dq_max", "tau_max", "kp_max", "kd_max", "max_torque_max",
])
def test_backend_limit_mismatch_is_rejected_even_with_same_model_and_count(field):
    package = ModelPackage.load(FIXTURES / "mock10")
    changed = list(getattr(package.info, field))
    changed[0] += 0.125
    with pytest.raises(ModelPackageError):
        package.validate_info(replace(package.info, **{field: tuple(changed)}))


def test_fractional_native_float32_limits_preserve_the_layout_contract():
    package = ModelPackage.load(FIXTURES / "mock6")
    lower = (-0.1,) + package.info.q_lower[1:]
    expected = replace(package.info, q_lower=lower)
    package = replace(package, info=expected)
    native_lower = struct.unpack("f", struct.pack("f", lower[0]))[0]
    actual = replace(expected, q_lower=(native_lower,) + lower[1:])
    package.validate_info(actual)
    assert layout_fingerprint(actual) == layout_fingerprint(expected)
    assert package.layout_fingerprint == layout_fingerprint(actual)
    different = replace(actual, q_lower=(-0.1001,) + lower[1:])
    with pytest.raises(ModelPackageError):
        package.validate_info(different)
    assert layout_fingerprint(different) != package.layout_fingerprint


@pytest.mark.parametrize("change", [
    lambda info: {"joint_names": info.joint_names[::-1]},
    lambda info: {"active_ids": info.active_ids[::-1]},
    lambda info: {"hand_dofs": (info.hand_dofs[0] + 1, info.hand_dofs[1])},
    lambda info: {"layout_version": info.layout_version + "-other"},
    lambda info: {"supported_modes": info.supported_modes + ("torque",)},
    lambda info: {"enable_values": (0,)},
    lambda info: {"model": info.model + "-other"},
])
def test_backend_layout_mismatch_is_rejected(change):
    package = ModelPackage.load(FIXTURES / "mock10")
    with pytest.raises(ModelPackageError):
        package.validate_info(replace(package.info, **change(package.info)))


@pytest.mark.parametrize("mutate", [
    lambda data: data.update(unknown_field="typo"),
    lambda data: data.pop("revision"),
    lambda data: data.update(schema_version=True),
    lambda data: data.update(schema_version=2),
    lambda data: data["info"].update(unknown_field="typo"),
    lambda data: data["info"]["joint_names"].__setitem__(1, data["info"]["joint_names"][0]),
    lambda data: data["units"].update(length="mm"),
    lambda data: data["units"]["joints"][0].update(position="deg"),
    lambda data: data["units"]["joints"][0].update(unknown_unit="rad"),
    lambda data: data["artifacts"]["urdf"].update(sha256="deadbeef"),
    lambda data: data["artifacts"]["urdf"].update(unknown_field="typo"),
    lambda data: data["groups"]["left_arm"]["tcp"].update(xyz=[0, 0]),
])
def test_malformed_packages_fail_before_use(tmp_path, mutate):
    path, payload = copied_package(tmp_path)
    mutate(payload)
    write_manifest(path, payload)
    with pytest.raises(ModelPackageError):
        ModelPackage.load(path)


@pytest.mark.parametrize("contents", [
    '{"schema_version":1,"schema_version":1}',
    '{"schema_version":NaN}',
    '{"schema_version":Infinity}',
    '[]',
    '{',
])
def test_invalid_json_and_duplicate_keys_are_rejected(tmp_path, contents):
    path = tmp_path / "model.json"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ModelPackageError):
        ModelPackage.load(path)


def test_duplicate_keys_are_rejected_in_an_otherwise_valid_package(tmp_path):
    path, payload = copied_package(tmp_path)
    path.write_text('{"schema_version":1,' + json.dumps(payload)[1:], encoding="utf-8")
    with pytest.raises(ModelPackageError):
        ModelPackage.load(path)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_joint_limits_are_rejected_in_an_otherwise_valid_package(tmp_path, value):
    path, payload = copied_package(tmp_path)
    payload["info"]["dq_max"][0] = value
    write_manifest(path, payload)
    with pytest.raises(ModelPackageError):
        ModelPackage.load(path)


@pytest.mark.parametrize("name", ["urdf", "profile"])
def test_changed_pinned_artifact_is_rejected(tmp_path, name):
    path, payload = copied_package(tmp_path)
    package = ModelPackage.load(path)
    pinned = artifact_path(path, payload, name)
    pinned.write_bytes(pinned.read_bytes() + b"\n<!-- changed -->\n")
    with pytest.raises(ModelPackageError):
        package.validate_artifacts()
    with pytest.raises(ModelPackageError):
        package.chain("left_arm")
    with pytest.raises(ModelPackageError):
        # Loading must not allow a subsequently constructed chain to use it.
        ModelPackage.load(path).chain("left_arm")


def test_missing_artifact_is_rejected(tmp_path):
    path, payload = copied_package(tmp_path)
    artifact_path(path, payload, "urdf").unlink()
    with pytest.raises(ModelPackageError):
        ModelPackage.load(path).validate_artifacts()


@pytest.mark.parametrize("change", ["name", "lower", "effort", "velocity"])
def test_repinning_does_not_hide_urdf_layout_or_limit_mismatch(tmp_path, change):
    path, payload = copied_package(tmp_path)
    urdf = artifact_path(path, payload, "urdf")
    tree = ET.parse(urdf)
    joint_name = payload["info"]["joint_names"][0]
    joint = tree.getroot().find(f"./joint[@name='{joint_name}']")
    assert joint is not None
    if change == "name":
        joint.set("name", joint_name + "_unexpected")
    else:
        limit = joint.find("limit")
        assert limit is not None
        # Tighten the URDF bound so the declared SDK limits are no longer safe.
        delta = 0.125 if change == "lower" else -0.125
        limit.set(change, str(float(limit.attrib[change]) + delta))
    tree.write(urdf, encoding="utf-8", xml_declaration=True)
    repin(path, payload, "urdf")
    with pytest.raises(ModelPackageError):
        ModelPackage.load(path).validate_artifacts()


def test_group_active_subset_preserves_full_chain_order(tmp_path):
    path, payload = copied_package(tmp_path)
    original = ModelPackage.load(path).chain("left_arm")
    selected = payload["groups"]["left_arm"]["joint_names"][-1:]
    payload["groups"]["left_arm"]["joint_names"] = selected
    write_manifest(path, payload)
    package = ModelPackage.load(path)
    chain = package.chain("left_arm")
    assert chain.joint_names == original.joint_names
    assert chain.active_joint_names == tuple(selected)
    assert chain.jacobian([0] * len(chain.joint_names)).shape == (6, len(chain.joint_names))


def test_group_cannot_select_a_joint_from_another_limb(tmp_path):
    path, payload = copied_package(tmp_path)
    payload["groups"]["left_arm"]["joint_names"] = payload["groups"]["right_leg"]["joint_names"]
    write_manifest(path, payload)
    with pytest.raises(ModelPackageError):
        ModelPackage.load(path).chain("left_arm")


def test_chains_are_independent_and_only_change_selected_limb():
    package = ModelPackage.load(FIXTURES / "mock10")
    first = package.chain("left_arm")
    second = package.chain("left_arm")
    right = package.chain("right_arm")
    leg = package.chain("left_leg")
    assert first is not second
    assert not set(first.joint_names) & set(right.joint_names)
    assert not set(first.joint_names) & set(leg.joint_names)
    seed = [0.0] * len(first.joint_names)
    neutral = second.forward(seed).matrix
    changed = list(seed)
    changed[0] = 0.25
    assert not np.allclose(first.forward(changed).matrix, neutral)
    np.testing.assert_allclose(second.forward(seed).matrix, neutral)
    # Public arrays are copies: editing one result cannot alter any chain.
    first.lower_limits[:] = 123
    assert np.all(first.lower_limits < 123)
    np.testing.assert_allclose(first.lower_limits, second.lower_limits)


def test_package_ik_obeys_stricter_deployment_limits(tmp_path):
    path, payload = copied_package(tmp_path, "mock6")
    original = ModelPackage.load(path).chain("left_arm")
    index = payload["info"]["joint_names"].index(original.joint_names[0])
    payload["info"]["q_lower"][index] = -0.1
    payload["info"]["q_upper"][index] = 0.1
    del payload["artifacts"]["profile"]  # Offline kinematics package.
    write_manifest(path, payload)
    limited = ModelPackage.load(path).chain("left_arm")
    np.testing.assert_array_equal(limited.lower_limits, [-0.1])
    np.testing.assert_array_equal(limited.upper_limits, [0.1])
    result = limited.inverse(original.forward([0.5]), [0.0], max_iterations=25)
    assert not result.converged
    assert -0.1 <= result.q[0] <= 0.1
    assert original.upper_limits[0] > 0.1
    with pytest.raises(KinematicsError):
        limited.with_position_limits([-0.2], [0.1])
    with pytest.raises(KinematicsError):
        limited.with_position_limits([0.1], [-0.1])
    with pytest.raises(KinematicsError):
        limited.inverse(limited.forward([0.0]), [0.2])


def test_validation_reads_external_references_without_rewriting_them(tmp_path):
    path, payload = copied_package(tmp_path)
    pinned_bytes = {}
    for name, reference in payload["artifacts"].items():
        external = artifact_path(path, payload, name).resolve()
        pinned_bytes[external] = external.read_bytes()
        reference["path"] = str(external)
    write_manifest(path, payload)
    package = ModelPackage.load(path)
    package.validate_artifacts()
    package.chain("left_arm").forward([0.0] * len(package.chain("left_arm").joint_names))
    for external, before in pinned_bytes.items():
        assert external.read_bytes() == before

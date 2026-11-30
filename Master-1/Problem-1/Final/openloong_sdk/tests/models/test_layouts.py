"""The host layout loads on its own and reads existing descriptors."""

import hashlib
import json
import shutil

import pytest

from openloong.config import ModelPackageError, load_model_layout, robot_directory
from openloong.kinematics import KinematicChain


def copy_layout(tmp_path):
    source = robot_directory("linglong_l_v2")
    shutil.copyfile(source / "robot.urdf", tmp_path / "robot.urdf")
    target = tmp_path / "layout.json"
    shutil.copyfile(source / "layout.json", target)
    return target


def test_linglong_layout_needs_only_its_descriptor_and_urdf(tmp_path):
    path = copy_layout(tmp_path)
    layout = load_model_layout(path)

    assert layout.joint_count == 31
    assert layout.groups["arms"] == layout.groups["left_arm"] + layout.groups["right_arm"]
    assert layout.groups["arms"] == layout.joint_names[:14]
    assert 18 not in layout.active_ids
    assert layout.default_bounds == load_model_layout("linglong_l_v2").default_bounds

    layout.urdf_path.write_bytes(layout.urdf_path.read_bytes() + b"\n")
    with pytest.raises(ModelPackageError, match="SHA256"):
        load_model_layout(path)


def test_linglong_layout_mirrors_urdf_limits_and_control_settings():
    layout = load_model_layout("linglong_l_v2")
    for side in ("left", "right"):
        group = layout.groups[f"{side}_arm"]
        chain = KinematicChain.from_urdf(
            layout.urdf_path, base_link="base_link",
            end_link=f"{side}_wrist_yaw_link", active_joints=group,
        )
        chain_index = {name: index for index, name in enumerate(chain.joint_names)}
        for name in group:
            layout_index = layout.joint_names.index(name)
            index = chain_index[name]
            assert layout.info.q_lower[layout_index] == pytest.approx(chain.lower_limits[index], abs=1e-12)
            assert layout.info.q_upper[layout_index] == pytest.approx(chain.upper_limits[index], abs=1e-12)
    assert layout.control == {"arm_max_speed_rad_s": 0.8, "arm_send_hz": 50.0}
    assert not layout.descriptor_path.with_name("arm82.json").exists()


def test_legacy_layout_reads_bounds_from_its_pinned_ini(tmp_path):
    path = copy_layout(tmp_path)
    legacy = json.loads(path.read_text())
    limits = legacy.pop("limits")
    legacy["format"] = "openloong-logical-layout-v1"
    legacy["profile_template"] = {
        "comments": [], "runtime": {"backend": "mock"}, "backend_runtime": {},
        "imu_limits": {"imu_rpy_abs_max": "3.5"},
    }
    metadata = {
        "model": legacy["model"],
        "layout_version": legacy["layout_version"],
        "joint_count": len(legacy["joint_names"]),
        "joint_names": ",".join(legacy["joint_names"]),
        "hand_dofs": ",".join(map(str, legacy["hand_dofs"])),
        "active_ids": ",".join(map(str, legacy["active_ids"])),
    }
    profile = tmp_path / "legacy.ini"
    profile.write_text("\n".join([
        "[robot]",
        *(f"{key}={value}" for key, value in metadata.items()),
        "[limits]",
        *(f"{key}=" + ",".join(map(str, array)) for key, array in limits.items()),
        "",
    ]))
    legacy["artifacts"]["profile"] = {
        "kind": "profile",
        "path": profile.name,
        "sha256": hashlib.sha256(profile.read_bytes()).hexdigest(),
    }
    path.write_text(json.dumps(legacy))

    layout = load_model_layout(path)

    assert layout.profile_path == profile
    assert layout.default_bounds == load_model_layout("linglong_l_v2").default_bounds

import pytest

from openloong.kinematics import KinematicChain, KinematicsError

from .conftest import joint, write_robot


@pytest.mark.parametrize("links,joints", [
    (["base", "base", "tip"], [joint("j", "base", "tip")]),
    (["base", "middle", "tip"], [joint("j", "base", "middle"), joint("j", "middle", "tip")]),
    (["base", "tip"], [joint("j", "absent", "tip")]),
    (["base", "tip"], [joint("j", "base", "absent")]),
    (["base", "other", "tip"], [joint("j1", "base", "tip"), joint("j2", "other", "tip")]),
    (["base", "tip"], [joint("j1", "base", "tip"), joint("j2", "tip", "base")]),
    (["base", "tip"], [joint("j", "base", "tip", limits="")]),
    (["base", "tip"], [joint("j", "base", "tip", limits="1 -1")]),
    (["base", "tip"], [joint("j", "base", "tip", limits="nan 1")]),
    (["base", "tip"], [joint("j", "base", "tip", xyz="nan 0 0")]),
    (["base", "tip"], [joint("j", "base", "tip", axis="0 0 0")]),
    (["base", "tip"], [joint("j", "base", "tip", kind="floating", limits="")]),
    (["base", "tip"], [joint("j", "base", "tip", kind="planar", limits="")]),
    (["base", "tip"], [joint("j", "base", "tip", extra='<mimic joint="driver"/>')]),
])
def test_invalid_or_unsupported_selected_urdf_is_rejected(tmp_path, links, joints):
    path = write_robot(tmp_path, links, joints)
    with pytest.raises(KinematicsError):
        KinematicChain.from_urdf(path, base_link="base", end_link="tip")


def test_malformed_xml_is_rejected(tmp_path):
    path = tmp_path / "broken.urdf"
    path.write_text('<robot name="broken"><link name="base">', encoding="utf-8")
    with pytest.raises(KinematicsError):
        KinematicChain.from_urdf(path, base_link="base", end_link="tip")


def test_missing_urdf_is_a_kinematics_error(tmp_path):
    with pytest.raises(KinematicsError):
        KinematicChain.from_urdf(tmp_path / "missing.urdf", base_link="base", end_link="tip")


@pytest.mark.parametrize("base,end", [("missing", "tip"), ("base", "missing"), ("tip", "base")])
def test_missing_links_or_unreachable_direction_are_rejected(planar_path, base, end):
    with pytest.raises(KinematicsError):
        KinematicChain.from_urdf(planar_path, base_link=base, end_link=end)


@pytest.mark.parametrize("active", [(), ("absent",), ("tool",), ("elbow", "elbow")])
def test_active_joints_must_be_a_nonempty_unique_movable_subset(planar_path, active):
    with pytest.raises(KinematicsError):
        KinematicChain.from_urdf(planar_path, base_link="base", end_link="tip", active_joints=active)


def test_unsupported_unselected_branch_does_not_hide_a_valid_chain(tmp_path):
    path = write_robot(tmp_path, ["base", "tip", "camera"], [
        joint("hinge", "base", "tip"),
        joint("floating_camera", "base", "camera", kind="floating", limits=""),
    ])
    chain = KinematicChain.from_urdf(path, base_link="base", end_link="tip")
    assert chain.joint_names == ("hinge",)


def test_continuous_joint_can_represent_more_than_one_turn(tmp_path):
    import math

    import numpy as np

    path = write_robot(tmp_path, ["base", "arm", "tip"], [
        joint("spin", "base", "arm", kind="continuous", limits=""),
        joint("tool", "arm", "tip", kind="fixed", xyz="0.8 0 0", limits=""),
    ])
    chain = KinematicChain.from_urdf(path, base_link="base", end_link="tip")
    assert np.isneginf(chain.lower_limits[0])
    assert np.isposinf(chain.upper_limits[0])
    np.testing.assert_allclose(chain.forward((4 * math.pi + math.pi / 2,)).position,
                               (0, 0.8, 0), atol=1e-12)

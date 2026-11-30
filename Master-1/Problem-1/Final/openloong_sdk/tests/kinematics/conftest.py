"""Small synthetic models with independent, analytically checkable geometry."""

from pathlib import Path

import pytest

from openloong.kinematics import KinematicChain


def write_robot(tmp_path: Path, links: list[str], joints: list[str], name="fixture") -> Path:
    path = tmp_path / f"{name}.urdf"
    path.write_text(
        f'<robot name="{name}">'
        + "".join(f'<link name="{link}"/>' for link in links)
        + "".join(joints)
        + "</robot>",
        encoding="utf-8",
    )
    return path


def joint(name, parent, child, kind="revolute", xyz="0 0 0", rpy="0 0 0",
          axis="0 0 1", limits="-3.3 3.3", extra=""):
    lower, upper = limits.split() if limits else (None, None)
    limit = (
        f'<limit lower="{lower}" upper="{upper}" effort="10" velocity="5"/>'
        if limits else ""
    )
    return (
        f'<joint name="{name}" type="{kind}">'
        f'<parent link="{parent}"/><child link="{child}"/>'
        f'<origin xyz="{xyz}" rpy="{rpy}"/><axis xyz="{axis}"/>'
        + limit + extra + "</joint>"
    )


@pytest.fixture
def planar_path(tmp_path):
    # Deliberately not stored in traversal order.
    return write_robot(tmp_path, ["base", "upper", "forearm", "tip"], [
        joint("tool", "forearm", "tip", "fixed", xyz="0.7 0 0", limits=""),
        joint("elbow", "upper", "forearm", xyz="1 0 0"),
        joint("shoulder", "base", "upper"),
    ], name="planar")


@pytest.fixture
def planar(planar_path):
    return KinematicChain.from_urdf(planar_path, base_link="base", end_link="tip")


@pytest.fixture
def cartesian_wrist_path(tmp_path):
    # Three translations and a colocated three-axis wrist give an unambiguous
    # full-pose IK fixture without depending on a robot calibration file.
    names = ["tx", "ty", "tz", "rx", "ry", "rz"]
    axes = ["1 0 0", "0 1 0", "0 0 1", "1 0 0", "0 1 0", "0 0 1"]
    links = ["base"] + [f"link_{i}" for i in range(6)]
    joints = [
        joint(name, links[i], links[i + 1],
              "prismatic" if i < 3 else "revolute", axis=axes[i],
              limits="-1 1" if i < 3 else "-3.3 3.3")
        for i, name in enumerate(names)
    ]
    return write_robot(tmp_path, links, joints, name="cartesian_wrist")


@pytest.fixture
def cartesian_wrist(cartesian_wrist_path):
    return KinematicChain.from_urdf(
        cartesian_wrist_path, base_link="base", end_link="link_5"
    )


@pytest.fixture
def spatial_path(tmp_path):
    axes = ["0 0 1", "0 1 0", "0 1 0", "1 0 0", "0 1 0", "0 0 1"]
    offsets = ["0.1 0.05 0.3", "0.2 0 0.1", "0.35 0 0", "0.25 0 0.1",
               "0.08 0 0", "0.07 0 0"]
    links = ["base"] + [f"l{i}" for i in range(6)] + ["tip"]
    joints = [
        joint(f"j{i}", links[i], links[i + 1], axis=axes[i], xyz=offsets[i])
        for i in range(6)
    ] + [joint("tool", "l5", "tip", "fixed", xyz="0.1 0.03 0.04", limits="")]
    return write_robot(tmp_path, links, joints, name="spatial")


@pytest.fixture
def spatial(spatial_path):
    return KinematicChain.from_urdf(spatial_path, base_link="base", end_link="tip",
                                    tcp_xyz=(0.03, -0.02, 0.08),
                                    tcp_rpy=(0.1, -0.2, 0.3))

import math

import numpy as np
import pytest

from openloong.kinematics import KinematicChain, KinematicsError, Pose

from .conftest import joint, write_robot


@pytest.mark.parametrize("q", [(0, 0), (math.pi / 2, 0), (0.4, -1.2), (2.2, 0.7)])
def test_planar_fk_matches_closed_form(planar, q):
    shoulder, elbow = q
    expected_position = (
        math.cos(shoulder) + 0.7 * math.cos(shoulder + elbow),
        math.sin(shoulder) + 0.7 * math.sin(shoulder + elbow),
        0.0,
    )
    pose = planar.forward(q)
    np.testing.assert_allclose(pose.position, expected_position, atol=1e-12)
    np.testing.assert_allclose(pose.matrix[:3, 0],
                               [math.cos(shoulder + elbow), math.sin(shoulder + elbow), 0],
                               atol=1e-12)
    assert planar.joint_names == ("shoulder", "elbow")
    assert planar.active_joint_names == ("shoulder", "elbow")
    assert planar.active_indices == (0, 1)


def test_fixed_transforms_and_tcp_are_applied_in_the_local_frame(tmp_path):
    path = write_robot(tmp_path, ["base", "mount", "arm", "tip"], [
        joint("mounting", "base", "mount", "fixed", xyz="1 2 3",
              rpy=f"0 0 {math.pi / 2}", limits=""),
        joint("hinge", "mount", "arm", xyz="0.5 0 0", axis="0 1 0"),
        joint("tool", "arm", "tip", "fixed", xyz="0.3 0 0.2",
              rpy=f"0 {math.pi / 2} 0", limits=""),
    ])
    chain = KinematicChain.from_urdf(path, base_link="base", end_link="tip",
                                     tcp_xyz=(0.1, 0.2, 0.3),
                                     tcp_rpy=(0, 0, math.pi / 2))
    expected = np.diag([-1.0, 1.0, -1.0, 1.0])
    expected[:3, 3] = (0.8, 2.6, 2.4)
    np.testing.assert_allclose(chain.forward((math.pi / 2,)).matrix, expected, atol=1e-12)


def test_prismatic_axis_is_normalized_and_rotated_by_joint_origin(tmp_path):
    path = write_robot(tmp_path, ["base", "slider", "tip"], [
        joint("slide", "base", "slider", "prismatic", xyz="0 1 0",
              rpy=f"0 0 {math.pi / 2}", axis="2 0 0", limits="-0.5 0.5"),
        joint("tool", "slider", "tip", "fixed", xyz="0.2 0 0", limits=""),
    ])
    chain = KinematicChain.from_urdf(path, base_link="base", end_link="tip")
    np.testing.assert_allclose(chain.forward((0.3,)).position, (0, 1.5, 0), atol=1e-12)
    np.testing.assert_allclose(chain.jacobian((0.3,)),
                               np.array([[0], [1], [0], [0], [0], [0]]), atol=1e-12)


def test_fixed_only_chain_has_zero_columns(tmp_path):
    path = write_robot(tmp_path, ["base", "tip"], [
        joint("tool", "base", "tip", "fixed", xyz="0.1 0.2 0.3", limits="")
    ])
    chain = KinematicChain.from_urdf(path, base_link="base", end_link="tip")
    assert chain.joint_names == ()
    assert chain.jacobian(()).shape == (6, 0)
    np.testing.assert_allclose(chain.forward(()).position, (0.1, 0.2, 0.3))


def test_active_joints_preserve_all_chain_coordinates_and_limit_ownership(planar_path):
    chain = KinematicChain.from_urdf(planar_path, base_link="base", end_link="tip",
                                     active_joints=("elbow",))
    assert chain.joint_names == ("shoulder", "elbow")
    assert chain.active_joint_names == ("elbow",)
    assert chain.active_indices == (1,)
    np.testing.assert_allclose(chain.lower_limits, [-3.3, -3.3])
    np.testing.assert_allclose(chain.upper_limits, [3.3, 3.3])
    lower = chain.lower_limits
    lower[0] = -999
    assert chain.lower_limits[0] == -3.3
    with pytest.raises(KinematicsError):
        chain.forward((0.2,))
    # FK is a geometric operation and must not silently clamp its input.
    q = (3.6, -3.7)
    pose = chain.forward(q)
    np.testing.assert_allclose(pose.position,
                               (math.cos(q[0]) + 0.7 * math.cos(sum(q)),
                                math.sin(q[0]) + 0.7 * math.sin(sum(q)), 0), atol=1e-12)


@pytest.mark.parametrize("q", [(), (0,), (0, 0, 0), ((0, 0),), (math.nan, 0), (0, math.inf)])
@pytest.mark.parametrize("method", ["forward", "jacobian"])
def test_configuration_shape_and_nonfinite_values_are_rejected(planar, q, method):
    with pytest.raises(KinematicsError):
        getattr(planar, method)(q)


@pytest.mark.parametrize("q", [
    (0.3, -0.6, 0.7, 0.2, -0.4, 0.5),
    (0, 0, 0, 0, 0, 0),
    (2.0, -0.4, 0.1, 1.2, -1.0, 0.3),
])
def test_spatial_jacobian_matches_independent_central_differences(spatial, q):
    q = np.asarray(q, dtype=float)
    analytical = spatial.jacobian(q)
    assert analytical.shape == (6, len(q))
    step = 1e-6
    rotation = spatial.forward(q).matrix[:3, :3]
    numeric = np.zeros_like(analytical)
    for index in range(len(q)):
        offset = np.zeros_like(q)
        offset[index] = step
        plus = spatial.forward(q + offset).matrix
        minus = spatial.forward(q - offset).matrix
        numeric[:3, index] = (plus[:3, 3] - minus[:3, 3]) / (2 * step)
        # dR/dq R.T is the spatial angular-velocity skew matrix.
        omega = ((plus[:3, :3] - minus[:3, :3]) / (2 * step)) @ rotation.T
        numeric[3:, index] = [omega[2, 1], omega[0, 2], omega[1, 0]]
    np.testing.assert_allclose(analytical, numeric, atol=2e-8, rtol=2e-7)


def test_cartesian_wrist_jacobian_covers_prismatic_columns(cartesian_wrist):
    jac = cartesian_wrist.jacobian((0.1, -0.2, 0.3, 0, 0, 0))
    np.testing.assert_allclose(jac, np.eye(6), atol=1e-12)


def test_different_models_keep_independent_state_across_interleaved_fk_and_ik(planar, tmp_path):
    # Reuse all link/joint names while changing the geometry, joint types, and
    # TCP so caches keyed by a robot or joint name cannot pass this check.
    path = write_robot(tmp_path, ["base", "upper", "forearm", "tip"], [
        joint("shoulder", "base", "upper", "prismatic", xyz="0 2 0", axis="1 0 0"),
        joint("elbow", "upper", "forearm", "prismatic", xyz="0 0.3 0", axis="0 0 1"),
        joint("tool", "forearm", "tip", "fixed", xyz="0.2 0 0", limits=""),
    ], name="different_model")
    slider = KinematicChain.from_urdf(path, base_link="base", end_link="tip",
                                      tcp_xyz=(0.1, 0.2, 0.3))
    q = (0.4, -0.2)
    planar_expected = (math.cos(0.4) + 0.7 * math.cos(0.2),
                       math.sin(0.4) + 0.7 * math.sin(0.2), 0)
    slider_target = Pose.from_rpy((0, 2.5, 0.8), (0, 0, 0))
    planar_target = Pose.from_rpy((1.7 * math.cos(0.2), 0.3 * math.sin(0.2), 0),
                                 (0, 0, -0.2))
    for _ in range(2):
        np.testing.assert_allclose(planar.forward(q).position, planar_expected, atol=1e-12)
        np.testing.assert_allclose(slider.forward(q).position, (0.7, 2.5, 0.1), atol=1e-12)
        slider_result = slider.inverse(slider_target, q)
        assert slider_result.converged, slider_result.reason
        np.testing.assert_allclose(slider_result.q, (-0.3, 0.5), atol=1e-4)
        planar_result = planar.inverse(planar_target, (0.15, -0.3))
        assert planar_result.converged, planar_result.reason
        np.testing.assert_allclose(planar.forward(planar_result.q).position,
                                   planar_target.position, atol=1e-4)

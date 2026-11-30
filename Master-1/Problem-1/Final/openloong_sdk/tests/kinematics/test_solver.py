import math

import numpy as np
import pytest

from openloong.kinematics import IKResult, KinematicChain, KinematicsError, Pose

from .conftest import joint, write_robot


def orientation_distance(actual: Pose, target: Pose) -> float:
    # Geodesic SO(3) angle checks the actual orientation, including >90°.
    relative = target.matrix[:3, :3] @ actual.matrix[:3, :3].T
    return math.acos(float(np.clip((np.trace(relative) - 1) / 2, -1, 1)))


def assert_report_matches_pose(result, actual, target):
    position_error = float(np.linalg.norm(np.asarray(actual.position) - target.position))
    angle_error = orientation_distance(actual, target)
    assert result.position_error == pytest.approx(position_error, abs=1e-9)
    assert result.orientation_error == pytest.approx(angle_error, abs=1e-7)
    assert isinstance(result.iterations, int) and result.iterations >= 0
    assert isinstance(result.reason, str) and result.reason


@pytest.mark.parametrize("target_q,seed", [
    ((0.45, -0.35, 0.25, 0.4, -0.45, 0.3), (-0.1, 0.1, -0.15, -0.1, 0.15, -0.2)),
    ((-0.2, 0.3, 0.4, 2.6, 0.2, -0.3), (0, 0, 0, 0.1, 0, 0)),
    ((0.1, -0.2, 0.3, math.pi - 1e-5, 0, 0), (0, 0, 0, 0.01, 0, 0)),
])
def test_full_pose_roundtrip_including_large_rotation(cartesian_wrist, target_q, seed):
    target = cartesian_wrist.forward(target_q)
    result = cartesian_wrist.inverse(target, seed, max_iterations=300)
    assert isinstance(result, IKResult)
    assert result.converged, result.reason
    assert result.joint_names == cartesian_wrist.active_joint_names
    actual = cartesian_wrist.forward(result.q)
    assert np.linalg.norm(np.asarray(actual.position) - target.position) <= 1e-4
    assert orientation_distance(actual, target) <= 1e-3
    assert_report_matches_pose(result, actual, target)


@pytest.mark.parametrize("target_q,seed", [
    ((0.65, -1.05), (-0.2, -0.3)),
    ((0.01, -0.02), (0.15, -0.2)),
])
def test_planar_position_only_roundtrip_and_near_singular_target(planar, target_q, seed):
    fk_target = planar.forward(target_q)
    # An unreachable out-of-plane target orientation must not prevent a
    # position-only solve from succeeding.
    target = Pose.from_rpy(fk_target.position, (1.3, -0.8, 0.4))
    result = planar.inverse(target, seed, position_only=True, max_iterations=300)
    assert result.converged, result.reason
    actual = planar.forward(result.q)
    assert np.linalg.norm(np.asarray(actual.position) - target.position) <= 1e-4
    assert result.orientation_error > 0.1
    assert_report_matches_pose(result, actual, target)


def test_serial_arm_full_pose_roundtrip_from_a_nearby_distinct_seed(spatial):
    target_q = np.array((0.4, -0.7, 0.9, 0.3, -0.5, 0.6))
    seed = target_q + np.array((-0.12, 0.16, -0.18, 0.1, 0.12, -0.14))
    target = spatial.forward(target_q)
    result = spatial.inverse(target, seed, max_iterations=300)
    assert result.converged, result.reason
    actual = spatial.forward(result.q)
    assert np.linalg.norm(np.asarray(actual.position) - target.position) <= 1e-4
    assert orientation_distance(actual, target) <= 1e-3
    assert_report_matches_pose(result, actual, target)


def test_active_subset_solve_and_merge_leave_other_joints_untouched(planar_path):
    chain = KinematicChain.from_urdf(planar_path, base_link="base", end_link="tip",
                                     active_joints=("elbow",))
    seed = [0.5, -0.6]
    target = chain.forward((seed[0], 0.7))
    result = chain.inverse(target, seed, position_only=True)
    assert result.converged, result.reason
    assert result.joint_names == ("elbow",)
    assert len(result.q) == 1
    assert seed == [0.5, -0.6]
    original = [123.0, seed[1], seed[0]]
    merged = result.merge_into(("unrelated", "elbow", "shoulder"), original)
    assert original == [123.0, seed[1], seed[0]]
    np.testing.assert_allclose(merged, [123.0, result.q[0], seed[0]])
    actual = chain.forward((merged[2], merged[1]))
    assert np.linalg.norm(np.asarray(actual.position) - target.position) <= 1e-4


def test_merge_rejects_ambiguous_or_incomplete_layout(cartesian_wrist):
    result = cartesian_wrist.inverse(cartesian_wrist.forward((0,) * 6), (0,) * 6)
    assert result.converged
    for names, values in [
        (("tx", "ty", "tz", "rx", "ry"), (0,) * 5),
        (("tx", "ty", "tz", "rx", "ry", "ry"), (0,) * 6),
        (cartesian_wrist.joint_names, (0,) * 5),
        (cartesian_wrist.joint_names, (0, 0, 0, 0, 0, math.nan)),
    ]:
        with pytest.raises(KinematicsError):
            result.merge_into(names, values)


def test_unreachable_target_returns_finite_bounded_failure(planar):
    target = Pose.from_rpy((10.0, -5.0, 2.0), (0, 0, 0))
    result = planar.inverse(target, (0.2, -0.3), position_only=True, max_iterations=35)
    assert not result.converged
    assert np.all(np.isfinite(result.q))
    assert np.all(np.asarray(result.q) >= planar.lower_limits - 1e-12)
    assert np.all(np.asarray(result.q) <= planar.upper_limits + 1e-12)
    assert math.isfinite(result.position_error) and math.isfinite(result.orientation_error)
    assert_report_matches_pose(result, planar.forward(result.q), target)
    with pytest.raises(KinematicsError):
        result.merge_into(planar.joint_names, (0.2, -0.3))


def test_joint_limits_can_make_a_geometrically_reachable_target_infeasible(tmp_path):
    path = write_robot(tmp_path, ["base", "tip"], [
        joint("slide", "base", "tip", "prismatic", axis="1 0 0", limits="-0.2 0.2")
    ])
    chain = KinematicChain.from_urdf(path, base_link="base", end_link="tip")
    result = chain.inverse(Pose.from_rpy((0.5, 0, 0), (0, 0, 0)), (0,),
                           position_only=True, max_iterations=30)
    assert not result.converged
    assert -0.2 <= result.q[0] <= 0.2
    assert result.position_error >= 0.3 - 1e-9


@pytest.mark.parametrize("iterations", [0, -1, True, 1.5, "10"])
def test_iteration_budget_must_be_a_positive_integer(planar, iterations):
    with pytest.raises(KinematicsError):
        planar.inverse(planar.forward((0.1, -0.2)), (0, 0), max_iterations=iterations)


@pytest.mark.parametrize("option,value", [
    ("position_tolerance", 0), ("position_tolerance", math.nan),
    ("orientation_tolerance", -1), ("orientation_tolerance", math.inf),
    ("damping", 0), ("damping", math.nan),
    ("max_step", 0), ("max_step", math.inf),
    ("orientation_weight", 0), ("orientation_weight", math.nan),
])
def test_invalid_solver_options_are_rejected(planar, option, value):
    with pytest.raises(KinematicsError):
        planar.inverse(planar.forward((0.1, -0.2)), (0, 0), **{option: value})


@pytest.mark.parametrize("seed", [(0,), (0, 0, 0), (math.nan, 0), (0, math.inf), (4.0, 0)])
def test_invalid_or_out_of_limits_seed_is_rejected(planar, seed):
    with pytest.raises(KinematicsError):
        planar.inverse(planar.forward((0.1, -0.2)), seed)


@pytest.mark.parametrize("target", [None, np.eye(4), (0.1, 0.2, 0.3)])
def test_target_must_be_a_pose(planar, target):
    with pytest.raises(KinematicsError):
        planar.inverse(target, (0, 0))


def test_straight_chain_radial_target_restart_is_deterministic_and_budgeted(planar):
    # At q=0 the linear Jacobian has no x component, so a purely radial
    # residual has zero first-order gradient. The target is inside the 2R
    # annulus (|1 - 0.7| < 1.2 < 1 + 0.7), so bending reaches it.
    target = Pose.from_rpy((1.2, 0, 0), (0, 0, 0))
    seed = np.zeros(2)
    without_restart = planar.inverse(target, seed, position_only=True, max_restarts=0)
    assert not without_restart.converged
    first = planar.inverse(target, seed, position_only=True, max_iterations=200)
    repeated = planar.inverse(target, seed, position_only=True, max_iterations=200)
    assert first.converged, first.reason
    assert repeated.converged, repeated.reason
    np.testing.assert_array_equal(first.q, repeated.q)
    assert first.iterations == repeated.iterations
    assert first.reason == repeated.reason
    assert first.iterations <= 200
    np.testing.assert_allclose(planar.forward(first.q).position, target.position, atol=1e-4)
    # Restarts consume the same outer-iteration budget, including an exhausted
    # budget that cannot move far enough to reach this target.
    exhausted = planar.inverse(target, seed, position_only=True, max_iterations=2,
                               max_restarts=99)
    assert not exhausted.converged
    assert 0 < exhausted.iterations <= 2
    assert np.all(np.isfinite(exhausted.q))
    assert np.all(np.asarray(exhausted.q) >= planar.lower_limits)
    assert np.all(np.asarray(exhausted.q) <= planar.upper_limits)
    np.testing.assert_array_equal(seed, np.zeros(2))

import math

import numpy as np
import pytest

from openloong.kinematics import KinematicsError, Pose


@pytest.mark.parametrize("rpy", [
    (0.2, -0.4, 0.6),
    (0.4, 2.1, -2.4),
    (math.pi - 1e-8, 0.0, 0.0),
    (0.0, 0.0, math.pi),
])
def test_rpy_uses_urdf_rz_ry_rx_without_folding_large_angles(rpy):
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    # Multiply elementary rotations, independently of quaternion conversion
    # and without using the SDK's RPY implementation as a reference.
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    expected = rz @ ry @ rx
    pose = Pose.from_rpy((0.3, -0.4, 0.5), rpy)
    np.testing.assert_allclose(pose.matrix[:3, :3], expected, atol=1e-12)
    np.testing.assert_allclose(pose.matrix[:3, 3], (0.3, -0.4, 0.5), atol=1e-12)
    np.testing.assert_allclose(Pose.from_matrix(pose.matrix).matrix, pose.matrix, atol=1e-12)


def test_quaternion_is_wxyz_normalized_and_inputs_are_owned():
    position = [1.0, 2.0, 3.0]
    quaternion = [2.0, 0.0, 0.0, 2.0]
    pose = Pose(position, quaternion)
    position[0], quaternion[0] = 99.0, 99.0
    assert tuple(pose.position) == (1.0, 2.0, 3.0)
    np.testing.assert_allclose(pose.quaternion, (2**-0.5, 0, 0, 2**-0.5))
    np.testing.assert_allclose(pose.matrix[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
                               atol=1e-12)
    exposed = pose.matrix
    exposed[:] = 0
    assert pose.matrix[3, 3] == 1.0


@pytest.mark.parametrize("position,quaternion", [
    ((0, 0), (1, 0, 0, 0)),
    ((0, 0, 0), (1, 0, 0)),
    ((0, math.nan, 0), (1, 0, 0, 0)),
    ((0, 0, 0), (1, 0, math.inf, 0)),
    ((0, 0, 0), (0, 0, 0, 0)),
])
def test_invalid_pose_vectors_are_rejected(position, quaternion):
    with pytest.raises(KinematicsError):
        Pose(position, quaternion)


@pytest.mark.parametrize("case", ["shape", "nan", "scaled", "reflection", "bottom_row"])
def test_from_matrix_rejects_nonrigid_or_nonfinite_transforms(case):
    matrix = np.eye(4)
    if case == "shape":
        matrix = np.eye(3)
    elif case == "nan":
        matrix[0, 3] = math.nan
    elif case == "scaled":
        matrix[0, 0] = 2.0
    elif case == "reflection":
        matrix[0, 0] = -1.0
    else:
        matrix[3, 0] = 0.1
    with pytest.raises(KinematicsError):
        Pose.from_matrix(matrix)


def test_from_rpy_rejects_nonfinite_angles():
    with pytest.raises(KinematicsError):
        Pose.from_rpy((0, 0, 0), (0, math.nan, 0))

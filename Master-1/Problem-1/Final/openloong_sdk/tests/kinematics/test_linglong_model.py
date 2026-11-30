"""FK and IK round trips with the bundled LingLong URDF."""

import numpy as np
import pytest

from openloong.config import load_model_layout
from openloong.kinematics import KinematicChain

from .test_solver import orientation_distance


BUNDLED_MODEL = load_model_layout("linglong_l_v2").urdf_path


@pytest.mark.parametrize("side", ["left", "right"])
def test_linglong_arm_model_deterministic_fk_ik_roundtrip(side):
    chain = KinematicChain.from_urdf(BUNDLED_MODEL, base_link="base_link",
                                     end_link=f"{side}_wrist_yaw_link")
    assert len(chain.joint_names) == 7
    assert all(name.startswith(f"{side}_") for name in chain.joint_names)
    assert np.all(np.isfinite(chain.lower_limits))
    assert np.all(np.isfinite(chain.upper_limits))
    target_q = chain.lower_limits + 0.45 * (chain.upper_limits - chain.lower_limits)
    seed = target_q + np.array([0.08, -0.06, 0.05, -0.08, 0.06, -0.04, 0.07])
    target = chain.forward(target_q)
    result = chain.inverse(target, seed, max_iterations=300)
    assert result.converged, result.reason
    actual = chain.forward(result.q)
    assert np.linalg.norm(np.asarray(actual.position) - target.position) <= 1e-4
    assert orientation_distance(actual, target) <= 1e-3
    assert np.all(np.asarray(result.q) >= chain.lower_limits)
    assert np.all(np.asarray(result.q) <= chain.upper_limits)

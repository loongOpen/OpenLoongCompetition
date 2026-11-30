"""Bounded, local inverse kinematics using only NumPy.

This is a damped least-squares solver, not an HQP implementation. It optimizes
one weighted Cartesian residual and never commands a robot or loads native code.
"""
from __future__ import annotations

import math
from numbers import Integral, Real
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .types import IKResult, KinematicsError, Pose, _rotation_vector

if TYPE_CHECKING:
    from .model import KinematicChain


def _scalar(value: float, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise KinematicsError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (ValueError, OverflowError) as error:
        raise KinematicsError(f"{name} must be a finite number") from error
    if not math.isfinite(result) or (result < 0 if allow_zero else result <= 0):
        qualifier = "nonnegative" if allow_zero else "positive"
        raise KinematicsError(f"{name} must be finite and {qualifier}")
    return result


def _integer(value: int, name: str, *, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise KinematicsError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _norm(vector: np.ndarray) -> float:
    """Avoid overflowing the intermediate sum of squares."""
    return math.hypot(*(float(value) for value in vector))


def _log_jacobian_inverse(rotation_error: np.ndarray) -> np.ndarray:
    """Right SO(3) log differential for a spatial angular-velocity Jacobian."""
    angle = _norm(rotation_error)
    x, y, z = rotation_error
    skew = np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))
    if angle < 1e-5:
        coefficient = 1.0 / 12.0 + angle * angle / 720.0
    else:
        # Half-angle form stays finite at pi, unlike an expression using sin(angle).
        half = 0.5 * angle
        coefficient = (1.0 - half * math.cos(half) / math.sin(half)) / (angle * angle)
    return np.eye(3) + 0.5 * skew + coefficient * (skew @ skew)


def _limited_step(direction: np.ndarray, maximum: float) -> np.ndarray:
    """Limit the Euclidean step without overflow from a large DLS direction."""
    largest = float(np.max(np.abs(direction), initial=0.0))
    if largest == 0.0:
        return direction.copy()
    if not math.isfinite(largest):
        return np.zeros_like(direction)
    scaled = direction / largest
    scaled_norm = _norm(scaled)
    if largest > maximum / scaled_norm:
        return scaled * (maximum / scaled_norm)
    return direction.copy()


def _dls_step(
    jacobian: np.ndarray,
    residual: np.ndarray,
    q: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    damping: float,
) -> np.ndarray:
    """Resolve after removing joints whose DLS direction leaves an active bound."""
    free = lower < upper
    step = np.zeros(q.size)
    for _ in range(q.size + 1):
        if not np.any(free):
            return step
        u, singular, vh = np.linalg.svd(jacobian[:, free], full_matrices=False)
        scale = np.maximum(singular, damping)
        normalized_singular = singular / scale
        normalized_damping = damping / scale
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            gains = (normalized_singular / (
                normalized_singular ** 2 + normalized_damping ** 2
            )) / scale
            step[free] = vh.T @ (gains * (u.T @ residual))
        if not np.all(np.isfinite(step)):
            return np.zeros(q.size)
        outward = free & (((q <= lower) & (step < 0)) | ((q >= upper) & (step > 0)))
        if not np.any(outward):
            return step
        free[outward] = False
        step[outward] = 0.0
    return step


def solve_ik(
    chain: KinematicChain,
    target: Pose,
    seed: Sequence[float],
    *,
    position_only: bool = False,
    position_tolerance: float = 1e-4,
    orientation_tolerance: float = 1e-3,
    max_iterations: int = 200,
    damping: float = 1e-3,
    max_step: float = 0.15,
    orientation_weight: float = 0.3,
    max_restarts: int = 4,
) -> IKResult:
    """Find a bounded local IK solution for a runtime URDF chain and its TCP.

    ``seed`` contains every movable joint in ``chain.joint_names`` order. Only
    ``chain.active_indices`` may change, and the result contains those active
    joints in ``chain.active_joint_names`` order. An invalid or out-of-limit seed
    raises :class:`KinematicsError`; it is never silently clipped.

    The primary objective is ``||position_error||**2 +
    orientation_weight**2 * ||SO3_log(target_R @ current_R.T)||**2``. In
    ``position_only`` mode only the first term is optimized. Position is in
    metres, orientation in radians, and ``max_step`` bounds the Euclidean joint
    increment in native URDF units (radians for revolute joints, metres for
    prismatic joints). Every ordinary step uses projected DLS and backtracking;
    a projected gradient direction is tried if that direction cannot improve.

    At most ``max_restarts`` deterministic small perturbations may leave a
    stalled iterate, including a straight-chain singularity. They stay within
    joint limits and ``max_step``, consume the same iteration budget, and may
    temporarily increase the objective. No random state is used. The returned
    candidate is always the best encountered weighted-residual candidate, or a
    candidate satisfying both requested tolerances. This local algorithm does
    not guarantee finding every reachable pose or proving unreachability.

    Convergence always uses the original, unmodified target. Both residuals are
    reported even in position-only mode. ``iterations`` counts attempted outer
    iterations, including perturbations, and never exceeds ``max_iterations``.
    Failure reasons are ``max_iterations``, ``stalled``, ``no_active_joints``, or
    ``numerical_failure``; a failed result is never marked as converged.
    """
    if not isinstance(target, Pose):
        raise KinematicsError("target must be a Pose")
    if not isinstance(position_only, (bool, np.bool_)):
        raise KinematicsError("position_only must be a bool")
    position_only = bool(position_only)
    position_tolerance = _scalar(position_tolerance, "position_tolerance")
    orientation_tolerance = _scalar(orientation_tolerance, "orientation_tolerance")
    damping = _scalar(damping, "damping")
    max_step = _scalar(max_step, "max_step")
    orientation_weight = _scalar(orientation_weight, "orientation_weight", allow_zero=position_only)
    max_iterations = _integer(max_iterations, "max_iterations", minimum=1)
    max_restarts = _integer(max_restarts, "max_restarts", minimum=0)

    try:
        seed_values = tuple(seed)
        if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) for value in seed_values):
            raise KinematicsError("seed must be a finite numeric joint vector")
        q = np.asarray(seed_values, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise KinematicsError("seed must be a finite joint vector") from error
    count = len(chain.joint_names)
    if q.shape != (count,) or not np.all(np.isfinite(q)):
        raise KinematicsError(f"seed must contain {count} finite joint values")
    lower = np.asarray(chain.lower_limits, dtype=float)
    upper = np.asarray(chain.upper_limits, dtype=float)
    if (lower.shape != q.shape or upper.shape != q.shape
            or np.any(np.isnan(lower)) or np.any(np.isnan(upper))
            or np.any(lower > upper)):
        raise KinematicsError("chain has invalid joint limits")
    if np.any(q < lower) or np.any(q > upper):
        raise KinematicsError("seed violates URDF joint limits")
    indices = np.asarray(chain.active_indices, dtype=int)
    active_lower, active_upper = lower[indices], upper[indices]
    target_matrix = target.matrix

    def evaluate(candidate: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        matrix = chain.forward(candidate).matrix
        with np.errstate(over="ignore", invalid="ignore"):
            position_error = target_matrix[:3, 3] - matrix[:3, 3]
            rotation_error = _rotation_vector(target_matrix[:3, :3] @ matrix[:3, :3].T)
        if not np.all(np.isfinite(position_error)) or not np.all(np.isfinite(rotation_error)):
            raise KinematicsError("target or chain produces a nonfinite Cartesian residual")
        position_norm = _norm(position_error)
        orientation_norm = _norm(rotation_error)
        if position_only:
            residual = position_error
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                residual = np.concatenate((position_error, orientation_weight * rotation_error))
        score = _norm(residual)
        if not all(math.isfinite(value) for value in (position_norm, orientation_norm, score)):
            raise KinematicsError("Cartesian residual is too large for finite computation")
        return residual, rotation_error, position_norm, orientation_norm, score

    def converged(state: tuple[np.ndarray, np.ndarray, float, float, float]) -> bool:
        return state[2] <= position_tolerance and (position_only or state[3] <= orientation_tolerance)

    def result(candidate: np.ndarray, state: tuple[np.ndarray, np.ndarray, float, float, float],
               iterations: int, reason: str) -> IKResult:
        return IKResult(
            joint_names=tuple(chain.active_joint_names),
            q=tuple(float(value) for value in candidate[indices]),
            converged=converged(state),
            position_error=state[2],
            orientation_error=state[3],
            iterations=iterations,
            reason=reason,
        )

    state = evaluate(q)
    if converged(state):
        return result(q, state, 0, "converged")
    if not indices.size:
        return result(q, state, 0, "no_active_joints")
    best_q, best_state = q.copy(), state
    restarts = 0
    tiny_progress = 0

    def backtrack(step: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, float, float, float]] | None:
        step = _limited_step(step, max_step)
        if not np.any(step):
            return None
        scale = 1.0
        for _ in range(16):
            candidate = q.copy()
            with np.errstate(over="ignore", invalid="ignore"):
                candidate[indices] = np.clip(q[indices] + scale * step, active_lower, active_upper)
            if not np.all(np.isfinite(candidate)):
                scale *= 0.5
                continue
            if np.array_equal(candidate, q):
                return None
            candidate_state = evaluate(candidate)
            if converged(candidate_state) or candidate_state[4] < state[4]:
                return candidate, candidate_state
            scale *= 0.5
        return None

    for iteration in range(1, max_iterations + 1):
        jacobian = np.asarray(chain.jacobian(q), dtype=float)
        if jacobian.shape != (6, count) or not np.all(np.isfinite(jacobian)):
            raise KinematicsError("chain must provide a finite 6-by-N spatial Jacobian")
        jacobian = jacobian[:, indices]
        if position_only:
            task_jacobian = jacobian[:3]
        else:
            task_jacobian = np.vstack((
                jacobian[:3], orientation_weight * (_log_jacobian_inverse(state[1]) @ jacobian[3:]),
            ))
        if not np.all(np.isfinite(task_jacobian)):
            return result(best_q, best_state, iteration, "numerical_failure")
        try:
            step = _dls_step(task_jacobian, state[0], q[indices], active_lower, active_upper, damping)
        except np.linalg.LinAlgError:
            return result(best_q, best_state, iteration, "numerical_failure")
        accepted = backtrack(step)
        if accepted is None:
            # Scaling both factors preserves the gradient direction and avoids
            # overflow without introducing an unconstrained fallback candidate.
            j_scale = float(np.max(np.abs(task_jacobian), initial=0.0))
            e_scale = float(np.max(np.abs(state[0]), initial=0.0))
            if j_scale > 0 and e_scale > 0:
                gradient = (task_jacobian / j_scale).T @ (state[0] / e_scale)
                gradient[((q[indices] <= active_lower) & (gradient < 0))
                         | ((q[indices] >= active_upper) & (gradient > 0))] = 0.0
                accepted = backtrack(gradient)
        if accepted is not None:
            candidate, candidate_state = accepted
            improvement = state[4] - candidate_state[4]
            tiny_progress = tiny_progress + 1 if improvement <= 1e-12 * max(state[4], 1e-12) else 0
            q, state = candidate, candidate_state
            if converged(state):
                return result(q, state, iteration, "converged")
            if state[4] < best_state[4]:
                best_q, best_state = q.copy(), state
            if tiny_progress < 4:
                continue
        if restarts >= max_restarts:
            return result(best_q, best_state, iteration, "stalled")

        # A deterministic alternating bend and its opposite, then a uniform
        # bend and its opposite. Frozen and zero-width joints never move.
        pattern = np.ones(indices.size)
        if (restarts // 2) % 2 == 0:
            pattern[1::2] = -1.0
        if restarts % 2:
            pattern *= -1.0
        pattern[active_lower == active_upper] = 0.0
        perturbation = _limited_step(pattern, min(max_step, 0.1))
        candidate = q.copy()
        candidate[indices] = np.clip(q[indices] + perturbation, active_lower, active_upper)
        # If all directions point out of bounds, try the opposite before
        # spending this one restart. This is still the same bounded iteration.
        if np.array_equal(candidate, q):
            candidate[indices] = np.clip(q[indices] - perturbation, active_lower, active_upper)
        restarts += 1
        tiny_progress = 0
        if not np.array_equal(candidate, q):
            q, state = candidate, evaluate(candidate)
            if converged(state):
                return result(q, state, iteration, "converged")
            if state[4] < best_state[4]:
                best_q, best_state = q.copy(), state
    return result(best_q, best_state, max_iterations, "max_iterations")

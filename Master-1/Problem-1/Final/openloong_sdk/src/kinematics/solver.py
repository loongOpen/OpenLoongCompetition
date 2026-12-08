"""Bounded, local inverse kinematics using only NumPy.

This is a damped least-squares solver, not an HQP implementation. It optimizes
one weighted Cartesian residual and never commands a robot or loads native code.
"""
from __future__ import annotations

import math
from numbers import Integral, Real
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .types import IKResult, KinematicsError, Pose, _rotation_vector_unchecked, _skew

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
    skew = _skew(rotation_error)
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
    *,
    weights: np.ndarray | None = None,
    posture_step: np.ndarray | None = None,
) -> np.ndarray:
    """Resolve after removing joints whose DLS direction leaves an active bound."""
    free = lower < upper
    step = np.zeros(q.size)
    unit_weights = np.ones(q.size) if weights is None else weights
    inv_weights = 1.0 / unit_weights
    for _ in range(q.size + 1):
        if not np.any(free):
            return step
        j_free = jacobian[:, free] * inv_weights[free]
        u, singular, vh = np.linalg.svd(j_free, full_matrices=False)
        scale = np.maximum(singular, damping)
        normalized_singular = singular / scale
        normalized_damping = damping / scale
        denom = normalized_singular ** 2 + normalized_damping ** 2
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            gains = (normalized_singular / denom) / scale
            tilde_step = vh.T @ (gains * (u.T @ residual))
            if posture_step is not None:
                v0 = unit_weights[free] * posture_step[free]
                proj = (normalized_singular ** 2) / denom
                tilde_step = tilde_step + (v0 - vh.T @ (proj * (vh @ v0)))
            step[free] = inv_weights[free] * tilde_step
        if not np.all(np.isfinite(step)):
            return np.zeros(q.size)
        outward = free & (((q <= lower) & (step < 0)) | ((q >= upper) & (step > 0)))
        if not np.any(outward):
            return step
        free[outward] = False
        step[outward] = 0.0
    return step


def _numeric_vector(values: Sequence[float], expected_sizes: tuple[int, ...], label: str,
                    *, positive: bool = False, nonnegative: bool = False) -> np.ndarray:
    if isinstance(values, (str, bytes)):
        raise KinematicsError(f"{label} must be a finite numeric vector")
    try:
        items = tuple(values)
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in items):
            raise KinematicsError(f"{label} must be a finite numeric vector")
        arr = np.asarray(items, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise KinematicsError(f"{label} must be a finite numeric vector") from error
    if arr.ndim != 1 or arr.size not in expected_sizes or not np.all(np.isfinite(arr)):
        sizes = " or ".join(str(n) for n in dict.fromkeys(expected_sizes))
        raise KinematicsError(f"{label} must contain {sizes} finite values")
    if positive and np.any(arr <= 0):
        raise KinematicsError(f"{label} must contain positive values")
    if nonnegative and np.any(arr < 0):
        raise KinematicsError(f"{label} must contain nonnegative values")
    return arr


def _solve_system(
    *,
    q_init: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    indices: np.ndarray,
    active_names: tuple[str, ...],
    evaluate_tasks,
    jacobian_tasks,
    position_tolerance: float,
    orientation_tolerance: float,
    max_iterations: int,
    damping: float,
    max_step: float,
    max_restarts: int,
    weights: np.ndarray | None,
    posture_ref: np.ndarray | None,
    posture_weight: float,
    wrap_mask: np.ndarray | None = None,
) -> IKResult:
    q = q_init.copy()
    active_lower, active_upper = lower[indices], upper[indices]
    unit_weights = np.ones(indices.size) if weights is None else weights

    def converged(state) -> bool:
        return state[5] <= position_tolerance and (state[3] or state[6] <= orientation_tolerance)

    def posture_distance(candidate: np.ndarray) -> float:
        if posture_ref is None or posture_weight <= 0.0:
            return 0.0
        return _norm(unit_weights * (candidate[indices] - posture_ref))

    def build_result(candidate: np.ndarray, state, iterations: int, reason: str) -> IKResult:
        q_act = candidate[indices].copy()
        if wrap_mask is not None and np.any(wrap_mask):
            q_act[wrap_mask] = (q_act[wrap_mask] + math.pi) % (2.0 * math.pi) - math.pi
        return IKResult(
            joint_names=active_names,
            q=tuple(float(value) for value in q_act),
            converged=converged(state),
            position_error=state[1],
            orientation_error=state[2],
            iterations=iterations,
            reason=reason,
        )

    state = evaluate_tasks(q)
    if not indices.size:
        return build_result(q, state, 0, "converged" if converged(state) else "no_active_joints")
    if converged(state) and posture_weight <= 0.0:
        return build_result(q, state, 0, "converged")

    best_q, best_state = q.copy(), state
    restarts = 0
    tiny_progress = 0

    def backtrack(step: np.ndarray, *, nullspace_only: bool = False):
        step = _limited_step(step, max_step)
        if not np.any(step):
            return None
        current_posture = posture_distance(q) if nullspace_only else 0.0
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
            candidate_state = evaluate_tasks(candidate)
            if nullspace_only:
                if converged(candidate_state) and posture_distance(candidate) < current_posture - 1e-7:
                    return candidate, candidate_state
            elif converged(candidate_state) or candidate_state[4] < state[4]:
                return candidate, candidate_state
            scale *= 0.5
        return None

    for iteration in range(1, max_iterations + 1):
        task_jacobian = jacobian_tasks(q, state)
        if not np.all(np.isfinite(task_jacobian)):
            return build_result(best_q, best_state, iteration, "numerical_failure")

        if converged(state):
            # Nullspace posture refinement on the converged self-motion manifold.
            p_step = posture_weight * (posture_ref - q[indices])
            try:
                step = _dls_step(task_jacobian, state[0], q[indices], active_lower, active_upper, damping,
                                 weights=weights, posture_step=p_step)
            except np.linalg.LinAlgError:
                return build_result(q, state, iteration - 1, "converged")
            accepted = backtrack(step, nullspace_only=True)
            if accepted is None:
                return build_result(q, state, iteration - 1, "converged")
            prev_posture = posture_distance(q)
            q, state = accepted
            best_q, best_state = q.copy(), state
            if prev_posture - posture_distance(q) <= 1e-5:
                return build_result(q, state, iteration, "converged")
            continue

        p_step = posture_weight * (posture_ref - q[indices]) if posture_weight > 0.0 and posture_ref is not None else None
        try:
            step = _dls_step(task_jacobian, state[0], q[indices], active_lower, active_upper, damping,
                             weights=weights, posture_step=p_step)
        except np.linalg.LinAlgError:
            return build_result(best_q, best_state, iteration, "numerical_failure")
        accepted = backtrack(step)
        if accepted is None and p_step is not None:
            # Never allow secondary posture bias to block primary Cartesian descent.
            try:
                primary = _dls_step(task_jacobian, state[0], q[indices], active_lower, active_upper, damping,
                                    weights=weights, posture_step=None)
            except np.linalg.LinAlgError:
                return build_result(best_q, best_state, iteration, "numerical_failure")
            accepted = backtrack(primary)
        if accepted is None:
            j_scale = float(np.max(np.abs(task_jacobian), initial=0.0))
            e_scale = float(np.max(np.abs(state[0]), initial=0.0))
            if j_scale > 0 and e_scale > 0:
                gradient = (task_jacobian / j_scale).T @ (state[0] / e_scale)
                if weights is not None:
                    gradient = gradient / (weights ** 2)
                gradient[((q[indices] <= active_lower) & (gradient < 0))
                         | ((q[indices] >= active_upper) & (gradient > 0))] = 0.0
                accepted = backtrack(gradient)
        if accepted is not None:
            candidate, candidate_state = accepted
            improvement = state[4] - candidate_state[4]
            tiny_progress = tiny_progress + 1 if improvement <= 1e-12 * max(state[4], 1e-12) else 0
            q, state = candidate, candidate_state
            if converged(state):
                best_q, best_state = q.copy(), state
                if posture_weight <= 0.0:
                    return build_result(q, state, iteration, "converged")
                continue
            if state[4] < best_state[4]:
                best_q, best_state = q.copy(), state
            if tiny_progress < 4:
                continue
        if restarts >= max_restarts:
            return build_result(best_q, best_state, iteration, "stalled")

        pattern = np.ones(indices.size)
        if (restarts // 2) % 2 == 0:
            pattern[1::2] = -1.0
        if restarts % 2:
            pattern *= -1.0
        pattern[active_lower == active_upper] = 0.0
        perturbation = _limited_step(pattern, min(max_step, 0.1))
        candidate = q.copy()
        candidate[indices] = np.clip(q[indices] + perturbation, active_lower, active_upper)
        if np.array_equal(candidate, q):
            candidate[indices] = np.clip(q[indices] - perturbation, active_lower, active_upper)
        restarts += 1
        tiny_progress = 0
        if not np.array_equal(candidate, q):
            q, state = candidate, evaluate_tasks(candidate)
            if converged(state):
                best_q, best_state = q.copy(), state
                if posture_weight <= 0.0:
                    return build_result(q, state, iteration, "converged")
                continue
            if state[4] < best_state[4]:
                best_q, best_state = q.copy(), state
    if converged(best_state):
        return build_result(best_q, best_state, max_iterations, "converged")
    return build_result(best_q, best_state, max_iterations, "max_iterations")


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
    posture_target: Sequence[float] | None = None,
    posture_weight: float = 0.0,
    joint_weights: Sequence[float] | None = None,
    task_weights: Sequence[float] | None = None,
    weight_frame: str = "base",
) -> IKResult:
    """Find a bounded local IK solution for a runtime URDF chain and its TCP.

    ``seed`` contains every movable joint in ``chain.joint_names`` order. Only
    ``chain.active_indices`` may change, and the result contains those active
    joints in ``chain.active_joint_names`` order. An invalid or out-of-limit seed
    raises :class:`KinematicsError`; it is never silently clipped.

    Optional ``task_weights`` gives 6 nonnegative weights ``(wx, wy, wz, wrx, wry, wrz)``
    expressed in ``weight_frame`` (``"base"`` or target ``"local"`` TCP frame), enabling
    5-DoF cylindrical grips or compliant pedal orientation constraints. Optional
    ``posture_weight > 0`` projects a secondary attraction toward ``posture_target``
    into the damped task nullspace without sacrificing Cartesian convergence.
    """
    if not isinstance(target, Pose):
        raise KinematicsError("target must be a Pose")
    if not isinstance(position_only, (bool, np.bool_)):
        raise KinematicsError("position_only must be a bool")
    if weight_frame not in ("base", "local"):
        raise KinematicsError("weight_frame must be 'base' or 'local'")
    position_only = bool(position_only)
    position_tolerance = _scalar(position_tolerance, "position_tolerance")
    orientation_tolerance = _scalar(orientation_tolerance, "orientation_tolerance")
    damping = _scalar(damping, "damping")
    max_step = _scalar(max_step, "max_step")
    tw = _numeric_vector(task_weights, (6,), "task_weights", nonnegative=True) if task_weights is not None else None
    if tw is not None and position_only and np.any(tw[3:] > 0):
        raise KinematicsError("cannot combine position_only=True with nonzero orientation task_weights")
    ignore_ori = position_only or (tw is not None and not bool(np.any(tw[3:] > 0)))
    orientation_weight = _scalar(orientation_weight, "orientation_weight", allow_zero=ignore_ori or tw is not None)
    posture_weight = _scalar(posture_weight, "posture_weight", allow_zero=True)
    max_iterations = _integer(max_iterations, "max_iterations", minimum=1)
    max_restarts = _integer(max_restarts, "max_restarts", minimum=0)

    count = len(chain.joint_names)
    q = _numeric_vector(seed, (count,), "seed")
    lower = np.asarray(chain.lower_limits, dtype=float)
    upper = np.asarray(chain.upper_limits, dtype=float)
    if (lower.shape != q.shape or upper.shape != q.shape
            or np.any(np.isnan(lower)) or np.any(np.isnan(upper))
            or np.any(lower > upper)):
        raise KinematicsError("chain has invalid joint limits")
    if np.any(q < lower) or np.any(q > upper):
        raise KinematicsError("seed violates URDF joint limits")
    indices = np.asarray(chain.active_indices, dtype=int)
    active_count = indices.size

    weights = None
    if joint_weights is not None:
        raw_weights = _numeric_vector(joint_weights, (active_count, count), "joint_weights", positive=True)
        weights = raw_weights if raw_weights.size == active_count else raw_weights[indices]

    posture_ref = None
    if posture_target is not None:
        raw_posture = _numeric_vector(posture_target, (active_count, count), "posture_target")
        posture_ref = raw_posture if raw_posture.size == active_count else raw_posture[indices]
        posture_ref = np.clip(posture_ref, lower[indices], upper[indices])
    elif posture_weight > 0.0 and active_count:
        finite = np.isfinite(lower[indices]) & np.isfinite(upper[indices])
        posture_ref = np.where(finite, 0.5 * (lower[indices] + upper[indices]), q[indices])

    wrap_mask = None
    if hasattr(chain, "_continuous_mask") and active_count:
        wrap_mask = chain._continuous_mask[indices] & np.isinf(lower[indices]) & np.isinf(upper[indices])

    target_matrix = target.matrix
    rot_d = target_matrix[:3, :3]
    pos_d = target_matrix[:3, 3]
    local_frame = weight_frame == "local"
    has_fast_fk = hasattr(chain, "_forward_rt") and hasattr(chain, "_jacobian_unchecked")
    w_pos = tw[:3] if tw is not None else None
    w_rot = tw[3:] if tw is not None else None
    pos_mask = (w_pos > 0) if w_pos is not None else None
    rot_mask = (w_rot > 0) if w_rot is not None else None

    def evaluate(candidate: np.ndarray):
        if has_fast_fk:
            rot, pos = chain._forward_rt(candidate)
        else:
            mat = chain.forward(candidate).matrix
            rot, pos = mat[:3, :3], mat[:3, 3]
        with np.errstate(over="ignore", invalid="ignore"):
            position_error = pos_d - pos
            rotation_error = _rotation_vector_unchecked(rot_d @ rot.T)
        if not np.all(np.isfinite(position_error)) or not np.all(np.isfinite(rotation_error)):
            raise KinematicsError("target or chain produces a nonfinite Cartesian residual")
        position_norm = _norm(position_error)
        orientation_norm = _norm(rotation_error)
        if tw is None:
            if position_only:
                residual = position_error
            else:
                with np.errstate(over="ignore", invalid="ignore"):
                    residual = np.concatenate((position_error, orientation_weight * rotation_error))
            conv_pos, conv_ori = position_norm, orientation_norm
        else:
            e_p = (rot_d.T @ position_error) if local_frame else position_error
            e_r = (rot_d.T @ rotation_error) if local_frame else rotation_error
            with np.errstate(over="ignore", invalid="ignore"):
                residual = (w_pos * e_p) if ignore_ori else np.concatenate((w_pos * e_p, w_rot * e_r))
            conv_pos = _norm(e_p[pos_mask]) if np.any(pos_mask) else 0.0
            conv_ori = _norm(e_r[rot_mask]) if not ignore_ori else 0.0
        score = _norm(residual)
        if not all(math.isfinite(v) for v in (position_norm, orientation_norm, conv_pos, conv_ori, score)):
            raise KinematicsError("Cartesian residual is too large for finite computation")
        return residual, position_norm, orientation_norm, ignore_ori, score, conv_pos, conv_ori, rotation_error

    def task_jacobian(candidate: np.ndarray, state) -> np.ndarray:
        if has_fast_fk:
            jacobian = chain._jacobian_unchecked(candidate)
        else:
            jacobian = np.asarray(chain.jacobian(candidate), dtype=float)
            if jacobian.shape != (6, count) or not np.all(np.isfinite(jacobian)):
                raise KinematicsError("chain must provide a finite 6-by-N spatial Jacobian")
        jacobian = jacobian[:, indices]
        if tw is None:
            if position_only:
                return jacobian[:3]
            return np.vstack((
                jacobian[:3], orientation_weight * (_log_jacobian_inverse(state[7]) @ jacobian[3:]),
            ))
        j_pos = (rot_d.T @ jacobian[:3]) if local_frame else jacobian[:3]
        if ignore_ori:
            return w_pos[:, None] * j_pos
        j_rot = _log_jacobian_inverse(state[7]) @ jacobian[3:]
        if local_frame:
            j_rot = rot_d.T @ j_rot
        return np.vstack((w_pos[:, None] * j_pos, w_rot[:, None] * j_rot))

    return _solve_system(
        q_init=q,
        lower=lower,
        upper=upper,
        indices=indices,
        active_names=tuple(chain.active_joint_names),
        evaluate_tasks=evaluate,
        jacobian_tasks=task_jacobian,
        position_tolerance=position_tolerance,
        orientation_tolerance=orientation_tolerance,
        max_iterations=max_iterations,
        damping=damping,
        max_step=max_step,
        max_restarts=max_restarts,
        weights=weights,
        posture_ref=posture_ref,
        posture_weight=posture_weight,
        wrap_mask=wrap_mask,
    )

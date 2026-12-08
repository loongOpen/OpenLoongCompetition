"""Whole-robot forward and inverse kinematics."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

import numpy as np

from .model import KinematicChain, _name
from .solver import _integer, _log_jacobian_inverse, _norm, _numeric_vector, _scalar, _solve_system
from .types import KinematicsError, Pose, _rotation_vector_unchecked, _vector, measured_in_bounds

if TYPE_CHECKING:
    from ..common import Configs


class Kinematics:
    """Evaluate endpoint poses and solve for joint angles using one robot configuration."""

    def __init__(self, configs: Configs) -> None:
        self._configs = configs
        self._urdf = configs._urdf_model
        self._indices = configs.joint_indices
        self._paths: dict[tuple[str, str], KinematicChain] = {}
        self._link_paths: dict[tuple[str, str], KinematicChain] = {}
        self._slots: dict[tuple[str, ...], tuple[int, ...]] = {}

    @property
    def chains(self) -> Mapping[str, KinematicChain]:
        """Named chains with their configured active axes and effective limits."""
        return self._configs._validated_chains

    def chain(self, name: str) -> KinematicChain:
        """Look up a configured chain by name."""
        try:
            return self.chains[name]
        except KeyError:
            raise ValueError(f"unknown chain {name!r}") from None

    def _project(self, chain: KinematicChain, positions: Sequence[float]) -> tuple[float, ...]:
        names = chain.joint_names
        if names not in self._slots:
            self._slots[names] = tuple(self._indices[name] for name in names)
        return tuple(positions[i] for i in self._slots[names])

    def chain_positions(self, name: str, q: Iterable[float]) -> tuple[float, ...]:
        """Project a full logical pose onto the chain's movable axes in URDF order."""
        positions = _vector(q, "joint positions", size=len(self._indices))
        return self._project(self.chain(name), positions)

    def chain_seed(self, name: str) -> tuple[float, ...]:
        """Return the configured initial positions in the chain's URDF order."""
        return self.chain_positions(name, self._configs.init_pos)

    def joint_pose(self, joint: str, q: Iterable[float], *, base_link: str = "base_link") -> Pose:
        """Return the named joint's child-link pose relative to an ancestor link.

        q contains the full configuration in logical joint order, in radians.
        The result includes the joint's own motion and uses the child-link origin.
        Position is in metres and quaternion order is (w, x, y, z).
        """
        key = (_name(base_link, "base_link"), _name(joint, "joint"))
        positions = _vector(q, "joint positions", size=len(self._indices))
        if key not in self._paths:
            if joint not in self._indices:
                raise KinematicsError(f"unknown logical joint {joint!r}")
            node = self._urdf.by_name.get(joint)
            if node is None:
                raise KinematicsError(f"joint {joint!r} has no geometry in the URDF")
            self._paths[key] = KinematicChain(self._urdf, base_link=base_link, end_link=node.child)
        chain = self._paths[key]
        return chain.forward(self._project(chain, positions))

    def link_pose(self, link: str, q: Iterable[float], *, base_link: str = "base_link") -> Pose:
        """Return any URDF link's pose (including fixed sensor/tool frames) relative to an ancestor link."""
        key = (_name(base_link, "base_link"), _name(link, "link"))
        positions = _vector(q, "joint positions", size=len(self._indices))
        if key not in self._link_paths:
            self._link_paths[key] = KinematicChain(self._urdf, base_link=key[0], end_link=key[1])
        chain = self._link_paths[key]
        return chain.forward(self._project(chain, positions))

    def _endpoint(self, name: str, tcp_offsets: Mapping[str, Pose] | None) -> KinematicChain:
        chain = self.chain(name)
        if tcp_offsets is not None and name in tcp_offsets:
            return chain.with_tcp(tcp_offsets[name])
        return chain

    def forward(self, q: Iterable[float], *, chains: Iterable[str] | None = None,
                base_pose: Pose | None = None, tcp_offsets: Mapping[str, Pose] | None = None) -> dict[str, Pose]:
        """Return the selected endpoint poses from a full measured or planned pose.

        TCP offsets are expressed in each end link. Each pose is relative to
        its chain base, optionally transformed by base_pose.
        """
        positions = _vector(q, "joint positions", size=len(self._indices))
        if isinstance(chains, str):
            chains = (chains,)
        names = self.chains if chains is None else chains
        poses = {}
        for name in names:
            chain = self._endpoint(name, tcp_offsets)
            pose = chain.forward(self._project(chain, positions))
            poses[name] = pose if base_pose is None else Pose.from_matrix(base_pose.matrix @ pose.matrix)
        return poses

    def inverse(
        self,
        seed: Iterable[float],
        targets: Mapping[str, Pose],
        *,
        position_only: Iterable[str] = (),
        base_pose: Pose | None = None,
        tcp_offsets: Mapping[str, Pose] | None = None,
        position_tolerance: float = 1e-4,
        orientation_tolerance: float = 1e-3,
        max_iterations: int = 200,
        damping: float = 1e-3,
        max_step: float = 0.15,
        orientation_weight: float = 0.3,
        max_restarts: int = 4,
        posture_target: Iterable[float] | None = None,
        posture_weight: float = 0.0,
        joint_weights: Iterable[float] | None = None,
        task_weights: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
        weight_frame: str = "base",
    ) -> tuple[float, ...]:
        """Solve endpoint targets (independent or coupled across shared joints) in logical joint order."""
        cfg = self._configs
        n_joints = len(self._indices)
        seed_arr = measured_in_bounds(_vector(seed, "seed", size=n_joints),
                                      cfg.limits.q_lower, cfg.limits.q_upper, joint_names=cfg.joint_order)
        if not isinstance(targets, Mapping):
            raise KinematicsError("targets must map chain names to poses")
        if weight_frame not in ("base", "local"):
            raise KinematicsError("weight_frame must be 'base' or 'local'")
        position_only = {position_only} if isinstance(position_only, str) else set(position_only)
        if position_only.difference(targets):
            raise KinematicsError("position_only contains a chain without a target")

        per_chain_tw: dict[str, np.ndarray | None] = {}
        if task_weights is None:
            for name in targets:
                per_chain_tw[name] = None
        elif isinstance(task_weights, Mapping):
            unknown_tw = set(task_weights) - set(targets)
            if unknown_tw:
                raise KinematicsError(f"task_weights contains chains without targets: {sorted(unknown_tw)}")
            for name in targets:
                raw_tw = task_weights.get(name)
                per_chain_tw[name] = (_numeric_vector(raw_tw, (6,), f"task_weights[{name}]", nonnegative=True)
                                      if raw_tw is not None else None)
        else:
            shared_tw = _numeric_vector(task_weights, (6,), "task_weights", nonnegative=True)
            for name in targets:
                per_chain_tw[name] = shared_tw
        for name, tw in per_chain_tw.items():
            if tw is not None and name in position_only and np.any(tw[3:] > 0):
                raise KinematicsError(f"{name}: cannot combine position_only with nonzero orientation task_weights")

        position_tolerance = _scalar(position_tolerance, "position_tolerance")
        orientation_tolerance = _scalar(orientation_tolerance, "orientation_tolerance")
        damping = _scalar(damping, "damping")
        max_step = _scalar(max_step, "max_step")
        needs_ori_weight = any(
            (name not in position_only and per_chain_tw[name] is None) for name in targets
        )
        orientation_weight = _scalar(orientation_weight, "orientation_weight", allow_zero=not needs_ori_weight)
        posture_weight = _scalar(posture_weight, "posture_weight", allow_zero=True)
        max_iterations = _integer(max_iterations, "max_iterations", minimum=1)
        max_restarts = _integer(max_restarts, "max_restarts", minimum=0)

        full_posture = (_numeric_vector(posture_target, (n_joints,), "posture_target")
                        if posture_target is not None else None)
        full_weights = (_numeric_vector(joint_weights, (n_joints,), "joint_weights", positive=True)
                        if joint_weights is not None else None)

        tasks = []
        for name, target in targets.items():
            chain = self._endpoint(name, tcp_offsets)
            if not isinstance(target, Pose):
                raise KinematicsError(f"{name}: target must be a Pose")
            if cfg.disabled_joints.intersection(chain.active_joint_names):
                raise KinematicsError(f"{name}: active_joints includes a disabled joint")
            if base_pose is not None:
                target = Pose.from_matrix(np.linalg.solve(base_pose.matrix, target.matrix))
            tasks.append((name, chain, target, name in position_only, per_chain_tw[name],
                          set(chain.active_joint_names), set(chain.joint_names)))

        # Group chains into connected components whenever one chain's active joints affect another chain.
        visited = [False] * len(tasks)
        result = seed_arr.copy()
        lower = np.asarray(cfg.limits.q_lower, dtype=float)
        upper = np.asarray(cfg.limits.q_upper, dtype=float)
        local_frame = weight_frame == "local"

        for start_idx in range(len(tasks)):
            if visited[start_idx]:
                continue
            component = []
            stack = [start_idx]
            visited[start_idx] = True
            while stack:
                cur = stack.pop()
                component.append(tasks[cur])
                _, _, _, _, _, active_a, all_a = tasks[cur]
                for other in range(len(tasks)):
                    if not visited[other]:
                        _, _, _, _, _, active_b, all_b = tasks[other]
                        if (active_a & all_b) or (active_b & all_a):
                            visited[other] = True
                            stack.append(other)

            if len(component) == 1:
                name, chain, target, pos_only, tw, _, _ = component[0]
                act_slots = [self._indices[j] for j in chain.active_joint_names]
                chain_posture = tuple(float(full_posture[i]) for i in act_slots) if full_posture is not None else None
                chain_weights = tuple(float(full_weights[i]) for i in act_slots) if full_weights is not None else None
                solved = chain.inverse(
                    target,
                    self._project(chain, seed_arr),
                    position_only=pos_only,
                    position_tolerance=position_tolerance,
                    orientation_tolerance=orientation_tolerance,
                    max_iterations=max_iterations,
                    damping=damping,
                    max_step=max_step,
                    orientation_weight=orientation_weight,
                    max_restarts=max_restarts,
                    posture_target=chain_posture,
                    posture_weight=posture_weight,
                    joint_weights=chain_weights,
                    task_weights=tw,
                    weight_frame=weight_frame,
                )
                if not solved.converged:
                    raise KinematicsError(
                        f"{name} IK failed ({solved.reason}), position error {solved.position_error:g} m"
                    )
                for joint, angle in zip(solved.joint_names, solved.q):
                    result[self._indices[joint]] = angle
                continue

            # Coupled multi-chain solve over the union of active logical slots.
            active_slots_set = {self._indices[j] for item in component for j in item[5]}
            indices = np.asarray(sorted(active_slots_set), dtype=int)
            active_names = tuple(cfg.joint_order[i] for i in indices)
            slot_to_col = {int(slot): col for col, slot in enumerate(indices)}
            comp_weights = full_weights[indices] if full_weights is not None else None
            if full_posture is not None:
                comp_posture = np.clip(full_posture[indices], lower[indices], upper[indices])
            elif posture_weight > 0.0 and indices.size:
                finite = np.isfinite(lower[indices]) & np.isfinite(upper[indices])
                comp_posture = np.where(finite, 0.5 * (lower[indices] + upper[indices]), seed_arr[indices])
            else:
                comp_posture = None

            specs = []
            comp_ignore_ori = True
            for name, chain, target, pos_only, tw, _, _ in component:
                chain_slots = np.asarray([self._indices[j] for j in chain.joint_names], dtype=int)
                col_map = [(chain_col, slot_to_col[int(s)]) for chain_col, s in enumerate(chain_slots)
                           if int(s) in slot_to_col]
                ign_ori = pos_only or (tw is not None and not bool(np.any(tw[3:] > 0)))
                if not ign_ori:
                    comp_ignore_ori = False
                t_mat = target.matrix
                specs.append((name, chain, t_mat[:3, :3], t_mat[:3, 3], pos_only, tw, ign_ori, chain_slots, col_map))

            def evaluate_coupled(candidate: np.ndarray, specs=specs, comp_ignore_ori=comp_ignore_ori):
                residuals = []
                rot_errors = []
                max_pos = 0.0
                max_ori = 0.0
                max_conv_pos = 0.0
                max_conv_ori = 0.0
                for _, chain, rot_d, pos_d, pos_only, tw, ign_ori, chain_slots, _ in specs:
                    rot, pos = chain._forward_rt(candidate[chain_slots])
                    with np.errstate(over="ignore", invalid="ignore"):
                        pos_err = pos_d - pos
                        rot_err = _rotation_vector_unchecked(rot_d @ rot.T)
                    if not np.all(np.isfinite(pos_err)) or not np.all(np.isfinite(rot_err)):
                        raise KinematicsError("target or chain produces a nonfinite Cartesian residual")
                    p_norm = _norm(pos_err)
                    o_norm = _norm(rot_err)
                    max_pos = max(max_pos, p_norm)
                    if not ign_ori:
                        max_ori = max(max_ori, o_norm)
                    if tw is None:
                        residuals.append(pos_err if pos_only else np.concatenate((pos_err, orientation_weight * rot_err)))
                        max_conv_pos = max(max_conv_pos, p_norm)
                        if not ign_ori:
                            max_conv_ori = max(max_conv_ori, o_norm)
                    else:
                        e_p = (rot_d.T @ pos_err) if local_frame else pos_err
                        e_r = (rot_d.T @ rot_err) if local_frame else rot_err
                        w_p, w_r = tw[:3], tw[3:]
                        residuals.append((w_p * e_p) if ign_ori else np.concatenate((w_p * e_p, w_r * e_r)))
                        if np.any(w_p > 0):
                            max_conv_pos = max(max_conv_pos, _norm(e_p[w_p > 0]))
                        if not ign_ori:
                            max_conv_ori = max(max_conv_ori, _norm(e_r[w_r > 0]))
                    rot_errors.append(rot_err)
                stacked = np.concatenate(residuals)
                score = _norm(stacked)
                if not all(math.isfinite(v) for v in (max_pos, max_ori, max_conv_pos, max_conv_ori, score)):
                    raise KinematicsError("Cartesian residual is too large for finite computation")
                return stacked, max_pos, max_ori, comp_ignore_ori, score, max_conv_pos, max_conv_ori, rot_errors

            def jacobian_coupled(candidate: np.ndarray, state, specs=specs, n_cols=indices.size):
                blocks = []
                for (_, chain, rot_d, _, pos_only, tw, ign_ori, chain_slots, col_map), rot_err in zip(specs, state[7]):
                    jac = chain._jacobian_unchecked(candidate[chain_slots])
                    rows = 3 if ign_ori else 6
                    sub = np.zeros((rows, n_cols), dtype=float)
                    if tw is None:
                        if pos_only:
                            for c_col, g_col in col_map:
                                sub[:, g_col] = jac[:3, c_col]
                        else:
                            mapped_rot = orientation_weight * (_log_jacobian_inverse(rot_err) @ jac[3:])
                            for c_col, g_col in col_map:
                                sub[:3, g_col] = jac[:3, c_col]
                                sub[3:, g_col] = mapped_rot[:, c_col]
                    else:
                        j_pos = (rot_d.T @ jac[:3]) if local_frame else jac[:3]
                        j_pos = tw[:3, None] * j_pos
                        if ign_ori:
                            for c_col, g_col in col_map:
                                sub[:, g_col] = j_pos[:, c_col]
                        else:
                            j_rot = _log_jacobian_inverse(rot_err) @ jac[3:]
                            if local_frame:
                                j_rot = rot_d.T @ j_rot
                            j_rot = tw[3:, None] * j_rot
                            for c_col, g_col in col_map:
                                sub[:3, g_col] = j_pos[:, c_col]
                                sub[3:, g_col] = j_rot[:, c_col]
                    blocks.append(sub)
                return np.vstack(blocks)

            solved = _solve_system(
                q_init=seed_arr,
                lower=lower,
                upper=upper,
                indices=indices,
                active_names=active_names,
                evaluate_tasks=evaluate_coupled,
                jacobian_tasks=jacobian_coupled,
                position_tolerance=position_tolerance,
                orientation_tolerance=orientation_tolerance,
                max_iterations=max_iterations,
                damping=damping,
                max_step=max_step,
                max_restarts=max_restarts,
                weights=comp_weights,
                posture_ref=comp_posture,
                posture_weight=posture_weight,
            )
            if not solved.converged:
                names_str = ", ".join(item[0] for item in component)
                raise KinematicsError(
                    f"coupled IK ({names_str}) failed ({solved.reason}), "
                    f"max position error {solved.position_error:g} m"
                )
            for joint, angle in zip(solved.joint_names, solved.q):
                result[self._indices[joint]] = angle

        return tuple(result.tolist())

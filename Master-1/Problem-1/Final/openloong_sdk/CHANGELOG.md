# Changelog

All notable changes to this project are documented here. The format follows
Keep a Changelog, and versions use semantic versioning.

## [0.13.0] - 2026-11-23

### Changed

- Renamed `prepare_arm82_trajectory()` to `prepare_arm_trajectory()`. The old
  function name is removed without a compatibility alias; update imports in
  host applications and GUI integrations.
- Updated `loong_gui_ctrl` and `loong_gui_sim` SDK sessions, examples and tests
  to the new function name.
- Version metadata is now 0.13.0.

### Verification

- `python -m pytest -q`: 231 passed.
- `loong_gui_ctrl` SDK session tests: 4 passed.
- `loong_gui_sim/sdk_session.py` compiles; no old SDK class or function name
  remains in active GUI code.

## [0.12.0] - 2026-11-23

### Changed

- Renamed `Arm82Client` to `ArmTargetClient`. The old name is removed without
  a compatibility alias; update imports and type annotations.
- Removed `robot/linglong_l_v2/arm82.json`. Arm position limits are now read
  from the bundled `robot.urdf`; `layout.json` keeps the logical topology and
  the `control` settings (`arm_max_speed_rad_s`, `arm_send_hz`).
- Mirrored URDF position limits into `layout.json` for joints present in the
  URDF. Head/waist slots absent from the URDF retain virtual layout bounds.
- `prepare_arm82_trajectory()` now builds its lower/upper limits from the URDF
  and reports `limits_source: "urdf"` in its settings.

### Fixed

- Removed the second arm-limit source that could disagree with the kinematic
  model. Trajectory validation and the initial-pose check now use the same
  URDF limits.

### Verification

- `python -m pytest -q`: 231 passed.
- Wheel build includes `layout.json` and `robot.urdf`, and no longer contains
  `arm82.json`.
- `examples/play_arms.py` still loads both bundled motions offline, and the
  prepared limits match the URDF arm chains.

## [0.11.0] - 2026-11-23

This release replaces the 0.10 host bridge stack with a small host-side SDK
for the stock LingLong arm interfaces and URDF kinematics.

### Added

- `openloong.control.Arm82Client` for sending 14 arm angles and two gripper
  angles to the native 301/82 UDP receiver on port 7667.
- `openloong.control.JntSdkClient` / `JntSdkState` for the 31 logical-joint,
  IMU, finger and plan feedback on UDP 8006.
- Bounded `MocapFrame` encode/decode, including optional wrist/head poses and
  gripper fields used by the native teleop protocol.
- `openloong.trajectory` for TXT trajectory loading, limit validation, speed
  limiting and playback through 301/82.
- `openloong.kinematics` for URDF forward kinematics, TCP Jacobians and
  bounded damped-least-squares inverse kinematics.
- `robot/linglong_l_v2` logical layout, 26-joint kinematics URDF and 82 arm
  limits; model files are bundled into wheels.
- Apache-2.0 `LICENSE`, `NOTICE`, this changelog and expanded package metadata.
- CI coverage for Python 3.10, 3.11 and 3.12, plus wheel installation and
  example smoke tests.

### Changed

- Python distribution is `openloong-sdk`; the import package remains
  `openloong` and maps directly to `src/`.
- Release metadata is now 0.11.0 and the package exports `__version__`.

### Removed

- The 0.10 `bridge/` C++ layer and the `RobotClient`/`JointCommand` API.
- `openloong.rl`, `openloong.service`, the AMP deployment and tele_wbc
  deployment examples.
- The 0.10 GUI/simulation integration and its validation logs. The old code
  remains available in the `v0.10.0` tag.

### Known limitations

- This repository does not implement RGB video pose estimation or a
  human-to-robot retargeting pipeline. It only consumes already-retargeted
  `MocapFrame` data or TXT joint trajectories.
- There is no head command, no per-finger command channel beyond the two
  gripper scalars, and no ready-pose/reset/stop API. The native controller's
  manual 81 transition is still required to return to the stand pose.
- The bundled URDF is a 26-joint kinematics subset (no head/waist joints and
  no mesh files). It is not a complete calibrated LingLong 2.0 model.
- Joint limits and conventions are not yet unified across the logical layout,
  the 82 driver layer and the URDF. Do not send IK output directly to 82
  without an explicit zero-offset/sign/limit mapping.
- Live `Arm82Client.send()` does not enforce joint-specific limits, speed,
  torque, feedback freshness or an operator-mode precondition. Those checks
  remain the caller's responsibility until the streaming client is added.

### Verification

- `python -m pytest -q`: 228 passed.
- `python -m pip wheel . --no-deps`: wheel builds with model resources.
- `examples/solve_ik.py` FK/IK example converges on the bundled URDF.
- `examples/play_arms.py` reads both bundled TXT motions offline.

## [0.10.0] - 2026-11-19

Previous release with the native bridge, `RobotClient`, RL inference plans,
tele_wbc deployment and GUI integration. See the `v0.10.0` tag.

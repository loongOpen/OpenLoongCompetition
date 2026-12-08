# Changelog

All notable changes to this project are documented here. The format follows
Keep a Changelog, and versions use semantic versioning.

## [0.16.0] - 2026-12-08 (`teleop-wbc-competition`)

- Split `openloong.control` into symmetrical read-only feedback (`feedback_protocol.py` + `feedback_client.py` `FeedbackClient`) and Plan 301 teleop streaming (`teleop_protocol.py` + `teleop_client.py` `TeleopClient`) modules, aligned with `main` 0.16.0 while exposing zero Plan 23 direct-write APIs or `AnkleMap`.
- Updated `examples/stream_retarget.py` and `examples/play_txt.py` to use `TeleopClient`, removed `examples/read_jntsdk_state.py`, and stripped internal `tests/` from the competition distribution.

## [0.15.1] - 2026-12-08 (`teleop-wbc-competition`)

- Scoped the competition branch exclusively to `plan_teleop_wbc` (Plan 301) with the clean `common` + `control` + `kinematics` 3-module layout: lower-body standing (`34`) and walking (`35`) remain owned by the locomotion plugin, while `JntSdkClient` manages read-only UDP `8006` telemetry and UDP `7667` upper-body + hand + head streaming (`send_upper_body`, `hold`, `send_mocap_frame`).
- Built smooth quintic $C^2$ startup lead-in, 2-frame identity head-reference anchoring, URDF limit/slew-rate clamping, and active pose holding directly into `JntSdkClient`.
- Removed Plan 23 direct motor/finger write APIs, parallel-ankle motor mapping (`AnkleMap`), and legacy TXT trajectory playback modules from the core SDK.

## [0.15.0] - 2026-12-04

- Selected six channels per hand by default on LingLong 2.0 (684 bytes); configured 6+1 deployments retain their native 664-byte layout.
- Added single-axis and full-frame Plan 23 PD, PVT and torque commands. Separated motor, IMU and finger reads and exposed single-channel hand control.
- Added calibrated per-leg pitch/roll to virtual motor mapping, its position inverse, and the LingLong 2.0 sole TCPs for FK/IK.
- Archived host interpolation, circle playback, walking policy inference and the robot experiment traces in the `test` branch.
- Added localhost protocol, endpoint kinematics and native ankle mapping tests.

## [0.14.0] development history

### Added

- Added a LingLong 2.0 AMP walking example and `JntSdkClient.stream_leg_torques()`. The example checks parallel-ankle motor effort with the calibrated `joint_map` library and streams twelve virtual joint torques through Plan 23.

- Added Y–Z and X–Z circles to `examples/move_wrist.py` with offline and live-pose preflight, continuous seven-axis Plan 23 position and velocity commands, and optional CSV feedback traces.

- Added `JntSdkClient.move_joints(targets_rad, *, duration_s)` for synchronized absolute joint targets on Linglong 2.0 Plan 23. Each control frame updates all named joints, and the call returns the final feedback once every requested joint settles.

### Changed

- Single-joint planning and Plan 23 moves use the recover Plan's half-cosine with peak speed and optional acceleration limits. The host samples position and velocity at the same monotonic time. Motion errors distinguish missing fresh feedback, a missed host control tick and a goal that failed to settle.
- `Configs.load("linglong2")` reads the local `configs/robots/<model>/param.json` and `robot.urdf`. The LingLong 2.0 initial pose and gains come from the top-level arrays of Vision 4.2.8 `plan_rl_amp.ini`.
- Use `Kinematics(cfg)` for joint poses, named chain lookup and projection, whole-body FK and IK, and single-joint trajectory planning with `plan_joint()`. This replaces the former `Robot` entry point and configuration methods.
- The Plan 23 client now uses the same robot parameter file as offline planning. Its UDP settings live under `jnt_sdk`, while the send period and joint gains use the common `dt`, `kp`, and `kd`. Removed the separate native profile loader and bundled deployment INI copies.
- Native Vision 4.2.8 relative moves read the starting pose and drive status from feedback. The SDK sets the command fields and monitors feedback deadlines, tracking error and settling. Bundled `linglong2` supports the online left-elbow example directly. Old `jnt_sdk.motion: null` entries still load. Review and remove any custom overrides before using the new settings.
- Removed Task, the task JSON loader, task-based module paths and bundled task configuration. Trajectories, policy inference and Cartesian targets now use a Configs instance.
- Moved `JointTrajectory` from `openloong.core.trajectory` to `openloong.kinematics.joint_trajectory`.
- Replaced `openloong.core.targets.ReachTargets` with `openloong.kinematics.cartesian_reach.CartesianReach`.

- Read joint and IMU telemetry from the native interface UDP endpoint. FK/IK, trajectory planning and optional policy inference are available offline.

### Removed

- Moved the native UDP motion loop into `JntSdkClient` and removed the private `control.native_move` module.
- Removed `JointTarget` and its exports from `openloong` and `openloong.control`.
- Removed `JointCapabilities`, `JointMode` and `JntSdkClient.capabilities`. The client checks the configured Plan 23 endpoint directly before motion.
- Removed the unused multi-joint quintic planner `interpolate_joints()`.
- Removed `prepare_trajectory()`, `column_limits()` and the `JointTrajectory.select()`, `.validate()` and `.with_speed_limit()` methods for preparing named multi-joint trajectories.
- Removed the unused `HandProfile` configuration type.
- Removed `JointTrajectory.with_entry()`, `JointTrajectory.duration_s` and `CartesianReach.planned_end_s()`. Use `trajectory.times_s[-1]` for the trajectory duration.
- Removed the repository test suite and its pytest extra. CI builds and installs the SDK distributions.

- Moved configuration loading to `openloong.common.configs`. Read the native endpoint from `Configs.load().jnt_sdk`.
- Removed `openloong.common.runtime` and the unused `VelocityWindow`, `compose`, `compose_frame` and `parallel` interfaces. `ControlStep` and `VelocityInput` remain available from `openloong` and now live in `openloong.control.types`.
- Removed `openloong.core.timing.CycleSchedule`, formerly used by the circle example.
- Removed `RobotInfo` from `openloong` and `openloong.control`. Use `Configs.load()` for joint order, active axes and limits.
- Removed the unused `hands=` argument from `JointConnection`. Use `jnt_sdk.hand_dofs` in the robot parameters for the native feedback layout.

- Removed SDK recording and TXT playback (`openloong.core.recording`, `TxtPlayer`, `TxtTargets`) and the `robot_log` writer. Applications can supply in-memory `JointTrajectory` values and use `JntSdkClient.read_state()` for telemetry.
- Removed the historical trajectory and ONNX compatibility imports. The current implementations live in `openloong.kinematics.joint_trajectory` and `openloong.policy.onnx`.

- Removed the former `resources/` tree and its `model_layout.py` descriptor loader. Both stock models now live only under `configs/robots/`.

- Removed the five bundled task configurations, their six example scripts and four sample motion files.
- Removed the custom Plan 411 transport, control sessions, receiver configuration exporter and online task launchers.

- Retired the SDK's 301/82 writer, gripper commands, and the Plan 930 / OLS1 playback protocol.
- Retired the SDK forwarding scripts `examples/seated_sim/run.py` and `examples/seated_sim/validate_flight.py`.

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
- Removed the former LingLong 2.0 `arm82.json`. Arm position limits are now read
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
- LingLong 2.0 logical layout, 26-joint kinematics URDF and 82 arm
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

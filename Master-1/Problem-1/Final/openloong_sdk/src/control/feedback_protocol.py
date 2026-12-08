"""Read-only little-endian UDP 8006 feedback packet decoder (jntSdkSensXStruct)."""
from __future__ import annotations

from itertools import islice
from math import isfinite
from struct import Struct, unpack_from

from .types import LOGICAL_JOINT_COUNT, ImuState, JntSdkState, JointValidationError

__all__ = ["decode_jntsdk_state"]

# The 31-joint body is followed by measured and target float32s for each finger.
# Each of the three blocks contains three values per logical joint.
_JOINT_BLOCK = 3 * LOGICAL_JOINT_COUNT
_FEEDBACK_BODY = Struct(f"<id2h16s2h4f9f{_JOINT_BLOCK}f{_JOINT_BLOCK}H{_JOINT_BLOCK}f")


def decode_jntsdk_state(
    payload: bytes,
    *,
    received_monotonic_ns: int | None = None,
    hand_dofs: tuple[int, int] = (6, 6),
    strict_layout: bool = False,
) -> JntSdkState:
    """Decode the 31-joint body and split finger arrays using the deployed driver's fingerDofs."""
    finger_bytes = len(payload) - _FEEDBACK_BODY.size
    if finger_bytes < 0 or finger_bytes % 8:
        raise ValueError("incomplete jntSdk body or finger feedback")
    values = _FEEDBACK_BODY.unpack_from(payload)
    size, timestamp, operator_key, plan_key, plan_name, run_state, task_state = values[:7]
    if size != len(payload):
        raise ValueError(f"jntSdk feedback declares {size} bytes, received {len(payload)}")
    values += unpack_from(f"<{finger_bytes // 4}f", payload, _FEEDBACK_BODY.size)
    if any(isinstance(value, float) and not isfinite(value) for value in values):
        raise ValueError("jntSdk feedback contains a non-finite value")

    left, right = hand_dofs
    if min(left, right) < 0 or left + right != finger_bytes // 8:
        if strict_layout:
            raise JointValidationError(
                f"configured fingerDofs={left},{right} does not match {finger_bytes // 8} feedback channels"
            )
        # The wire gives a total count only. Body telemetry is still usable.
        left = right = 0
    fields = iter(values[7:])

    def take(count: int) -> tuple:
        return tuple(islice(fields, count))

    return JntSdkState(
        timestamp=timestamp,
        received_monotonic_ns=received_monotonic_ns,
        operator_key=operator_key,
        plan_key=plan_key,
        plan_name=plan_name.split(b"\0", 1)[0].decode("utf-8"),
        run_state=run_state,
        task_state=task_state,
        joystick=take(4),
        imu=ImuState(
            rpy=take(3), gyro=take(3), acc=take(3),
            timestamp=timestamp, received_monotonic_ns=received_monotonic_ns,
        ),
        q=take(LOGICAL_JOINT_COUNT),
        dq=take(LOGICAL_JOINT_COUNT),
        tau=take(LOGICAL_JOINT_COUNT),
        driver_temperature=take(LOGICAL_JOINT_COUNT),
        driver_state=take(LOGICAL_JOINT_COUNT),
        driver_error=take(LOGICAL_JOINT_COUNT),
        target_q=take(LOGICAL_JOINT_COUNT),
        target_dq=take(LOGICAL_JOINT_COUNT),
        target_tau=take(LOGICAL_JOINT_COUNT),
        left_fingers=take(left),
        right_fingers=take(right),
        target_left_fingers=take(left),
        target_right_fingers=take(right),
    )

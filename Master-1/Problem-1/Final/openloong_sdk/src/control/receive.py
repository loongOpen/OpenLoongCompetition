"""Read joint and IMU feedback from the v4.2.7 jntSdk UDP port."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from math import isfinite
import socket
from struct import Struct
import time

from .types import ImuState


# Little-endian, packed fields: 31 virtual joints and 6 fingers per hand.
_FEEDBACK = Struct("<id2h16s2h4f9f93f93h93f24f")
# The server records the UDP peer before checking command length. Fill both
# header words with zero and omit the command body. Stock firmware logs a size
# mismatch for this probe and leaves the command path untouched.
_PEER_PROBE = b"\0\0\0\0"
# The stock interface drops an idle peer after 501 polls (about 2.5 s).
_PROBE_INTERVAL = 1.0
_MAX_DRAIN = 256


@dataclass(frozen=True)
class JntSdkState:
    """One interface feedback packet in the robot's virtual-joint order.

    ``timestamp`` is the robot interface's packet assembly time in seconds.
    The contest interface reserves zero to signal stalled source data.
    ``received_monotonic_ns`` is the local time at which the client dequeued
    the datagram. The wire format provides no individual sensor age or validity,
    so ``imu.valid`` remains false even when IMU samples are present.
    """

    timestamp: float
    received_monotonic_ns: int | None
    operator_key: int
    plan_key: int
    plan_name: str
    run_state: int
    task_state: int
    joystick: tuple[float, ...]
    imu: ImuState
    q: tuple[float, ...]
    dq: tuple[float, ...]
    tau: tuple[float, ...]
    driver_temperature: tuple[int, ...]
    driver_state: tuple[int, ...]
    driver_error: tuple[int, ...]
    target_q: tuple[float, ...]
    target_dq: tuple[float, ...]
    target_tau: tuple[float, ...]
    left_fingers: tuple[float, ...]
    right_fingers: tuple[float, ...]
    target_left_fingers: tuple[float, ...]
    target_right_fingers: tuple[float, ...]

    @property
    def source_stale(self) -> bool:
        """Whether the interface explicitly reported stalled source data."""
        return self.timestamp == 0.0


def decode_jntsdk_state(payload: bytes, *, received_monotonic_ns: int | None = None) -> JntSdkState:
    """Decode a single packed 1114-byte jntSdk feedback datagram."""
    if len(payload) != _FEEDBACK.size:
        raise ValueError(f"jntSdk feedback needs {_FEEDBACK.size} bytes, got {len(payload)}")
    values = _FEEDBACK.unpack(payload)
    size, timestamp, operator_key, plan_key, plan_name, run_state, task_state = values[:7]
    if size != _FEEDBACK.size:
        raise ValueError(f"jntSdk feedback declares {size} bytes, expected {_FEEDBACK.size}")
    if any(isinstance(value, float) and not isfinite(value) for value in values):
        raise ValueError("jntSdk feedback contains a non-finite value")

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
        imu=ImuState(rpy=take(3), gyro=take(3), acc=take(3)),
        q=take(31),
        dq=take(31),
        tau=take(31),
        driver_temperature=take(31),
        driver_state=take(31),
        driver_error=take(31),
        target_q=take(31),
        target_dq=take(31),
        target_tau=take(31),
        left_fingers=take(6),
        right_fingers=take(6),
        target_left_fingers=take(6),
        target_right_fingers=take(6),
    )


class JntSdkClient:
    """One feedback peer on the stock jntSdk UDP interface.

    The robot has one peer slot per port. Opening a monitoring session can
    occupy the jntSdk slot until the robot's idle-peer timeout expires. Peer
    registration and refresh run only during ``read_state()`` calls.
    Robot timestamps must increase within a client session. Open a new client
    if the robot's clock resets.
    """

    def __init__(self, host: str, port: int = 8006, *, timeout: float = 1.0) -> None:
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("jntSdk timeout must be finite and positive")
        self._timeout = timeout
        self._next_probe = 0.0
        self._last_timestamp: float | None = None
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._socket.connect((host, port))
        except BaseException:
            self._socket.close()
            raise

    def __enter__(self) -> JntSdkClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._socket.close()

    def read_state(self) -> JntSdkState:
        """Wait for new feedback or a source-status packet, or raise ``TimeoutError``."""
        deadline = time.monotonic() + self._timeout
        # A released peer can leave old poses queued while the application is paused.
        # Clear the receive queue before waiting for the next frame.
        self._socket.setblocking(False)
        for _ in range(_MAX_DRAIN):
            try:
                self._socket.recv(_FEEDBACK.size + 1)
            except BlockingIOError:
                break
        while True:
            now = time.monotonic()
            remaining = deadline - now
            if remaining <= 0:
                raise TimeoutError("timed out waiting for jntSdk feedback")
            if now >= self._next_probe:
                self._socket.settimeout(remaining)
                self._socket.send(_PEER_PROBE)
                now = time.monotonic()
                self._next_probe = now + _PROBE_INTERVAL
                remaining = deadline - now
                if remaining <= 0:
                    raise TimeoutError("timed out waiting for jntSdk feedback")

            self._socket.settimeout(min(remaining, self._next_probe - now))
            try:
                state = self._recv_state()
            except (TimeoutError, ValueError):
                continue
            if state.source_stale:
                return state
            if self._last_timestamp is not None and state.timestamp <= self._last_timestamp:
                continue
            self._last_timestamp = state.timestamp
            return state

    def _recv_state(self) -> JntSdkState:
        # The extra byte distinguishes oversized datagrams from exact frames.
        payload = self._socket.recv(_FEEDBACK.size + 1)
        return decode_jntsdk_state(payload, received_monotonic_ns=time.monotonic_ns())

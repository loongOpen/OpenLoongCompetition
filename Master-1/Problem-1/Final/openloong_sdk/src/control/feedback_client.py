"""Shared UDP 8006 feedback transport and read-only telemetry client (FeedbackClient)."""
from __future__ import annotations

from math import isfinite
from numbers import Real
import socket
from threading import Lock
import time
from typing import TYPE_CHECKING

from .feedback_protocol import decode_jntsdk_state
from .types import (
    LOGICAL_JOINT_ORDER,
    FingerState,
    FingersState,
    ImuState,
    JntSdkState,
    JointConnection,
    JointValidationError,
    MotorState,
    MotorsState,
    integer,
)

if TYPE_CHECKING:
    from ..common import Configs

__all__ = ["FeedbackClient"]

_PEER_PROBE = bytes(4)  # The interface registers the peer before checking the command length.
_PROBE_INTERVAL = 1.0
_MAX_FEEDBACK_GAP_S = 0.1
_TIMESTAMP_REBOOT_GAP_S = 1.0


def _joint_slot(joint: str | int) -> int:
    if isinstance(joint, str):
        try:
            return LOGICAL_JOINT_ORDER.index(joint)
        except ValueError:
            raise JointValidationError(f"unknown logical joint {joint!r}") from None
    return integer(joint, "logical joint index", maximum=len(LOGICAL_JOINT_ORDER) - 1)


def _hand_side(side: str) -> int:
    if side not in ("left", "right"):
        raise JointValidationError("hand side must be 'left' or 'right'")
    return 0 if side == "left" else 1


def _validate_timeout(timeout: float) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, Real) or not isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    return float(timeout)


class FeedbackClient:
    """Read-only UDP 8006 telemetry client and base transport for JntSdkClient and TeleopClient."""

    def __init__(
        self,
        host: str | JointConnection,
        port: int | None = None,
        *,
        configs: Configs | None = None,
        timeout: float = 1.0,
        _configured_hand_dofs: tuple[int, int] | None = None,
    ) -> None:
        checked_timeout = _validate_timeout(timeout)
        if isinstance(host, JointConnection):
            if port is not None:
                raise ValueError("set feedback_port on the connection")
            connection = host
            port = connection.feedback_port
        else:
            if configs is None and port is None:
                from ..common import Configs

                configs = Configs.load()
            connection = None

        if configs is not None and _configured_hand_dofs is None:
            jnt_ep = getattr(configs, "jnt_sdk", None)
            teleop_ep = getattr(configs, "teleop", None)
            if jnt_ep is not None:
                _configured_hand_dofs = jnt_ep.hand_dofs
            elif teleop_ep is not None:
                _configured_hand_dofs = teleop_ep.hand_dofs

        if port is None and configs is not None:
            jnt_ep = getattr(configs, "jnt_sdk", None)
            teleop_ep = getattr(configs, "teleop", None)
            port = jnt_ep.port if jnt_ep is not None else (teleop_ep.feedback_port if teleop_ep is not None else None)

        if port is None:
            raise ValueError("telemetry requires a configured native feedback port")
        if connection is None:
            connection = JointConnection(host, feedback_port=port)
        elif connection.feedback_port is None:
            connection = JointConnection(connection.host, feedback_port=port, command_port=connection.command_port)

        self._connection = connection
        self._configs = configs
        self._timeout = checked_timeout
        self._io_lock = Lock()
        self._configured_hand_dofs = _configured_hand_dofs
        self.feedback_hand_dofs = _configured_hand_dofs if _configured_hand_dofs is not None else (6, 6)
        self._next_probe = 0.0
        self._latest: JntSdkState | None = None
        self._seen: dict[str, float] = {}
        self._last_timestamp: float | None = None
        self._closed = False
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._socket.connect((connection.host, port))
        except BaseException:
            self._socket.close()
            raise

    @property
    def configs(self) -> Configs | None:
        return self._configs

    @property
    def connection(self) -> JointConnection:
        return self._connection

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_: object) -> None:
        self._close(suppress_errors=exc_type is not None)

    def close(self) -> None:
        """Finish any active session handoff, then close open UDP sockets."""
        self._close(suppress_errors=False)

    def _close(self, *, suppress_errors: bool) -> None:
        with self._io_lock:
            if self._closed:
                return
            try:
                self._on_before_close(suppress_errors=suppress_errors)
            finally:
                self._closed = True
                self._socket.close()
                self._on_after_close()

    def _on_before_close(self, *, suppress_errors: bool) -> None:
        pass

    def _on_after_close(self) -> None:
        pass

    def _on_component_read(self, frame: JntSdkState) -> None:
        pass

    def _on_clock_reset(self) -> None:
        pass

    def _should_probe_on_read(self) -> bool:
        return True

    def _validate_ready(self, state: JntSdkState) -> None:
        raise NotImplementedError

    def read_state(self) -> JntSdkState:
        """Read one full feedback packet (motors, IMU, fingers, joystick and plan status)."""
        state = self._read_component("state")
        if self.configs is None and (len(state.left_fingers), len(state.right_fingers)) != tuple(self.feedback_hand_dofs):
            raise JointValidationError("supply the matching left/right feedback_hand_dofs or robot configs")
        return state

    def read_motors(self) -> MotorsState:
        """Read logical axis positions, velocities, torques and driver diagnostics."""
        return self._read_component("motor").motors

    def read_motor(self, joint: str | int) -> MotorState:
        """Read one logical axis by name or zero-based slot."""
        i = _joint_slot(joint)
        return self._read_component(f"motor:{i}")._motor_at(i)

    def read_imu(self) -> ImuState:
        """Read body roll/pitch/yaw, angular velocity and acceleration."""
        return self._read_component("imu").imu

    def read_fingers(self) -> FingersState:
        """Read both hands' measured positions and echoed targets."""
        state = self._read_component("fingers")
        if self.configs is None and (len(state.left_fingers), len(state.right_fingers)) != tuple(self.feedback_hand_dofs):
            raise JointValidationError("supply the matching left/right feedback_hand_dofs or robot configs")
        return state.fingers

    def read_finger(self, side: str, index: int) -> FingerState:
        """Read one hand channel, indexed from zero within the selected hand."""
        hand = _hand_side(side)
        counts = self._configured_hand_dofs if self._configured_hand_dofs is not None else self.feedback_hand_dofs
        integer(index, f"{side} finger index", maximum=counts[hand] - 1)
        return self._read_component(f"finger:{side}:{index}")._finger_at(side, index)

    def _read_component(self, name: str) -> JntSdkState:
        with self._io_lock:
            if self._closed:
                raise RuntimeError("joint client is closed")
            frame = self._latest
            gap = min(self._timeout, _MAX_FEEDBACK_GAP_S)
            stale = (frame is None or frame.received_monotonic_ns is None
                     or time.monotonic() - frame.received_monotonic_ns / 1e9 >= gap)
            if stale or frame.timestamp == self._seen.get(name):
                frame = self._read_state(
                    timeout=self._timeout,
                    probe=stale or self._should_probe_on_read(),
                    drain=stale,
                )
            self._seen[name] = frame.timestamp
            self._on_component_read(frame)
            return frame

    def _read_state(self, *, timeout: float, probe: bool, drain: bool | None = None,
                    check_ready: bool = False) -> JntSdkState:
        if self._closed:
            raise RuntimeError("joint client is closed")
        if drain is None:
            drain = probe
        deadline = time.monotonic() + timeout
        if drain:
            self._socket.setblocking(False)
            while time.monotonic() < deadline:
                try:
                    self._socket.recv(1)
                except (BlockingIOError, ConnectionRefusedError):
                    break
            else:
                raise TimeoutError(f"jntSdk feedback timeout draining queued frames (limit {timeout:g} s)")
        newest = None
        hand_dofs = self._configured_hand_dofs if self._configured_hand_dofs is not None else self.feedback_hand_dofs
        while True:
            now = time.monotonic()
            remaining = deadline - now
            if remaining <= 0:
                if newest is not None:
                    break
                raise TimeoutError(f"jntSdk feedback timeout waiting for a newer valid frame (limit {timeout:g} s)")
            if probe and newest is None and now >= self._next_probe:
                self._socket.settimeout(remaining)
                try:
                    self._socket.send(_PEER_PROBE)
                except ConnectionRefusedError:
                    pass
                now = time.monotonic()
                self._next_probe = now + _PROBE_INTERVAL
                remaining = deadline - now
                if remaining <= 0:
                    continue

            try:
                if newest is None:
                    wait = min(remaining, max(0.0, self._next_probe - now)) if probe else remaining
                    self._socket.settimeout(min(wait, _MAX_FEEDBACK_GAP_S) if probe else wait)
                else:
                    self._socket.setblocking(False)
                data = self._socket.recv(65535)
                state = decode_jntsdk_state(
                    data,
                    received_monotonic_ns=time.monotonic_ns(),
                    hand_dofs=hand_dofs,
                    strict_layout=self.configs is not None,
                )
            except JointValidationError:
                raise
            except BlockingIOError:
                if newest is not None:
                    break
                continue
            except ConnectionRefusedError:
                if newest is not None:
                    break
                sleep_s = min(0.02, max(0.0, deadline - time.monotonic()))
                if sleep_s > 0:
                    time.sleep(sleep_s)
                if probe:
                    self._next_probe = min(self._next_probe, time.monotonic() + 0.1)
                continue
            except TimeoutError:
                if probe and newest is None:
                    self._next_probe = 0.0
                continue
            except ValueError:
                continue

            if self._last_timestamp is not None:
                if 0.0 <= self._last_timestamp - state.timestamp < _TIMESTAMP_REBOOT_GAP_S:
                    continue
                if state.timestamp < self._last_timestamp:
                    self._on_clock_reset()
                    self._seen.clear()
            self._last_timestamp = state.timestamp
            if check_ready:
                self._validate_ready(state)
            newest = state
            if drain:
                break
        self._latest = newest
        return newest

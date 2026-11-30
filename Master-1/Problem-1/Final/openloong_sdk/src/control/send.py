"""Send dual-arm targets to the original Tele WBC plan over UDP."""

from __future__ import annotations

from collections.abc import Iterable
import socket

from .mocap import MocapFrame


# The competition simulator recognizes a clean end of its 82 stream.
_HOLD_FINAL_PHASE = 0x4C4C3832


class ArmTargetClient:
    """Send arm targets to an existing native 301/82 receiver without changing its mode."""

    def __init__(self, host: str, port: int = 7667) -> None:
        self._address = (socket.gethostbyname(host), port)
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._index = 0

    def send(self, angles: Iterable[float], *, left_gripper_deg: float,
             right_gripper_deg: float, hold_after: bool = False) -> None:
        """Send 14 joint angles in radians, with the left arm first.

        Each gripper takes a separate angle in degrees. The caller controls the
        send rate. Sending a datagram does not confirm robot execution.
        ``hold_after`` marks a clean final frame for the competition simulator.
        """
        arms = tuple(angles)
        if len(arms) != 14:
            raise ValueError("expected 14 arm angles")
        # The native plan reads left and right arm angles from joint_pos[12:26].
        # Empty hand-pose arrays keep optional head and raw-pose tracking inactive.
        frame = MocapFrame(
            index=self._index,
            body_pos_w=(0.0, 0.0, 0.0),
            body_lin_vel_w=(0.0, 0.0, 0.0),
            body_quat_w=(1.0, 0.0, 0.0, 0.0),
            body_ang_vel_w=(0.0, 0.0, 0.0),
            joint_pos=(0.0,) * 12 + arms,
            joint_vel=(),
            left_hand=(),
            right_hand=(),
            left_gripper_deg=left_gripper_deg,
            right_gripper_deg=right_gripper_deg,
            tracking_phase=_HOLD_FINAL_PHASE if hold_after else 0,
        )
        self._socket.sendto(frame.encode(), self._address)
        self._index += 1

    @property
    def local_port(self) -> int:
        """Source UDP port assigned by the first send."""
        return self._socket.getsockname()[1]

    @property
    def last_frame_index(self) -> int:
        return self._index - 1

    def close(self) -> None:
        self._socket.close()

    def __enter__(self) -> ArmTargetClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

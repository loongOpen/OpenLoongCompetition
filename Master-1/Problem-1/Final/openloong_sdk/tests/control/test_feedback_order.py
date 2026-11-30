"""Verify the ordering of feedback datagrams that arrive after queue draining."""

from collections import deque
from struct import pack_into
from types import SimpleNamespace

import pytest

from openloong.control import receive


_TIMEOUT_S = 0.75


class _Clock:
    now = 0.0

    def monotonic(self):
        return self.now

    def monotonic_ns(self):
        return int(self.now * 1e9)


class _Peer:
    def __init__(self, clock):
        self.clock = clock
        self.incoming = deque()
        self.timeout = None

    def connect(self, address):
        pass

    def close(self):
        pass

    def setblocking(self, blocking):
        self.timeout = None if blocking else 0

    def settimeout(self, timeout):
        self.timeout = timeout

    def send(self, data):
        return len(data)

    def recv(self, size):
        if self.timeout == 0:
            raise BlockingIOError
        delay = 0.125
        if self.incoming and self.timeout >= delay:
            self.clock.now += delay
            return self.incoming.popleft()[:size]
        self.clock.now += self.timeout
        raise TimeoutError


@pytest.fixture
def feedback(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(receive, "time", clock)

    def open_client():
        peer = _Peer(clock)
        monkeypatch.setattr(receive, "socket", SimpleNamespace(
            AF_INET=receive.socket.AF_INET, SOCK_DGRAM=receive.socket.SOCK_DGRAM,
            socket=lambda *_: peer,
        ))
        return receive.JntSdkClient("offline", timeout=_TIMEOUT_S), peer

    return open_client, clock


def _packet(timestamp, plan_key=301, *, declared_size=1114):
    packet = bytearray(1114)
    pack_into("<id2h16s", packet, 0, declared_size, timestamp, 82, plan_key, b"teleop_wbc")
    return bytes(packet)


def test_read_ignores_reordered_and_duplicate_packets(feedback):
    open_client, _ = feedback
    client, peer = open_client()
    with client:
        peer.incoming.append(_packet(12.5, plan_key=100))
        assert client.read_state().plan_key == 100

        peer.incoming.extend((_packet(12.0), _packet(12.5), _packet(13.0, plan_key=100)))
        state = client.read_state()
        assert (state.timestamp, state.plan_key) == (13.0, 100)


def test_invalid_packet_does_not_advance_source_timestamp(feedback):
    open_client, _ = feedback
    client, peer = open_client()
    with client:
        peer.incoming.append(_packet(12.5))
        assert client.read_state().timestamp == 12.5

        peer.incoming.extend((_packet(100.0, declared_size=0), _packet(13.0)))
        assert client.read_state().timestamp == 13.0


def test_source_stale_packet_is_visible_without_resetting_order(feedback):
    open_client, _ = feedback
    client, peer = open_client()
    with client:
        peer.incoming.append(_packet(12.5))
        assert not client.read_state().source_stale

        peer.incoming.append(_packet(0.0))
        assert client.read_state().source_stale

        peer.incoming.extend((_packet(12.0), _packet(13.0)))
        assert client.read_state().timestamp == 13.0


def test_source_timestamp_survives_timeout_until_reconnect(feedback):
    open_client, clock = feedback
    client, peer = open_client()
    with client:
        peer.incoming.append(_packet(12.5))
        assert client.read_state().timestamp == 12.5

        peer.incoming.extend((_packet(12.5), _packet(0.5)))
        started = clock.now
        with pytest.raises(TimeoutError, match="timed out"):
            client.read_state()
        assert clock.now - started == pytest.approx(_TIMEOUT_S)

        peer.incoming.append(_packet(1.0))
        with pytest.raises(TimeoutError, match="timed out"):
            client.read_state()

    new_client, new_peer = open_client()
    with new_client:
        new_peer.incoming.append(_packet(1.0))
        assert new_client.read_state().timestamp == 1.0

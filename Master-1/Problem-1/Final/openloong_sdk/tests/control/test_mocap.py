"""Wire contract and parsing for the original MocapFrame protocol."""
from dataclasses import FrozenInstanceError, replace
import os
from pathlib import Path
import shutil
import struct
import subprocess

import pytest

from openloong.control.mocap import (
    MAX_PACKET_BYTES, MOCAP_FINGERPRINT, MocapDecodeError, MocapFrame,
    decode_mocap_frame, encode_mocap_frame,
)


def frame(index=137, **changes):
    fields = dict(index=index, body_pos_w=(0.25, -0.5, 1),
                  body_lin_vel_w=(2, -4, 8), body_quat_w=(1, 0, 0, 0),
                  body_ang_vel_w=(0.125, -0.25, 0.5),
                  joint_pos=tuple(i / 16 for i in range(26)),
                  joint_vel=(-0.25, 0.5, -0.75),
                  left_hand=(0.25, -0.5, 1, 1, 0, 0, 0,
                             0.5, -1, 2, 0, 1, 0, 0,
                             0.75, -1.5, 3, 0, 0, 1, 0),
                  right_hand=(0.25, -0.5, 1, 1, 0, 0, 0,
                              -0.5, 1, -2, 0, 0, 0, 1),
                  left_gripper_deg=10.5, right_gripper_deg=20.25, tracking_phase=2)
    fields.update(changes)
    return MocapFrame(**fields)


# Captured from the ORIGINAL lcm-gen 1.5.2 C++ header, not this Python codec.
# test_original_cpp_encoder_and_decoder also regenerates and consumes this
# fixture when the upstream checkout and C++ compiler are available.
CPP_GOLDEN = bytes.fromhex(
    "85314c801694da8a000000893e800000bf0000003f80000040000000c080000041000000"
    "3f8000000000000000000000000000003e000000be8000003f0000000000001a00000000"
    "3d8000003e0000003e4000003e8000003ea000003ec000003ee000003f0000003f100000"
    "3f2000003f3000003f4000003f5000003f6000003f7000003f8000003f8800003f900000"
    "3f9800003fa000003fa800003fb000003fb800003fc000003fc8000000000003be800000"
    "3f000000bf400000000000153e800000bf0000003f8000003f8000000000000000000000"
    "000000003f000000bf80000040000000000000003f80000000000000000000003f400000"
    "bfc000004040000000000000000000003f800000000000000000000e3e800000bf000000"
    "3f8000003f800000000000000000000000000000bf0000003f800000c000000000000000"
    "00000000000000003f8000004128000041a2000000000002")


CPP_FIXTURE = r'''
#include <iostream>
#include <iterator>
#include <vector>
#include "linglong_lcm/MocapFrame.hpp"
int main(int argc, char**) {
    linglong_lcm::MocapFrame frame;
    if (argc > 1) {
        std::vector<char> input((std::istreambuf_iterator<char>(std::cin)), {});
        if (frame.decode(input.data(), 0, input.size()) != int(input.size())) return 2;
        if (frame.index != 137 || frame.joint_pos_length != 26 ||
            frame.joint_vel_length != 3 || frame.left_hand_length != 21 ||
            frame.right_hand_length != 14 || frame.tracking_phase != 2) return 3;
        if (frame.body_pos_w[0] != .25f || frame.body_lin_vel_w[2] != 8.f ||
            frame.body_quat_w[0] != 1.f || frame.body_ang_vel_w[0] != .125f ||
            frame.joint_pos[25] != 25.f / 16 || frame.joint_vel[2] != -.75f ||
            frame.left_hand[16] != 3.f || frame.right_hand[9] != -2.f ||
            frame.left_gripper_deg != 10.5f || frame.right_gripper_deg != 20.25f) return 4;
    } else {
        frame.index = 137;
        const float body_pos[] = {.25f, -.5f, 1.f};
        const float body_vel[] = {2.f, -4.f, 8.f};
        const float body_quat[] = {1.f, 0.f, 0.f, 0.f};
        const float body_ang[] = {.125f, -.25f, .5f};
        std::copy(body_pos, body_pos + 3, frame.body_pos_w);
        std::copy(body_vel, body_vel + 3, frame.body_lin_vel_w);
        std::copy(body_quat, body_quat + 4, frame.body_quat_w);
        std::copy(body_ang, body_ang + 3, frame.body_ang_vel_w);
        frame.joint_pos_length = 26;
        for (int i = 0; i < 26; ++i) frame.joint_pos.push_back(i / 16.f);
        frame.joint_vel = {-.25f, .5f, -.75f};
        frame.joint_vel_length = frame.joint_vel.size();
        frame.left_hand = {.25f, -.5f, 1.f, 1.f, 0.f, 0.f, 0.f,
                           .5f, -1.f, 2.f, 0.f, 1.f, 0.f, 0.f,
                           .75f, -1.5f, 3.f, 0.f, 0.f, 1.f, 0.f};
        frame.left_hand_length = frame.left_hand.size();
        frame.right_hand = {.25f, -.5f, 1.f, 1.f, 0.f, 0.f, 0.f,
                            -.5f, 1.f, -2.f, 0.f, 0.f, 0.f, 1.f};
        frame.right_hand_length = frame.right_hand.size();
        frame.left_gripper_deg = 10.5f;
        frame.right_gripper_deg = 20.25f;
        frame.tracking_phase = 2;
    }
    std::vector<char> encoded(frame.getEncodedSize());
    if (frame.encode(encoded.data(), 0, encoded.size()) != int(encoded.size())) return 5;
    std::cout.write(encoded.data(), encoded.size());
}
'''


def test_original_cpp_golden_wire_contract():
    assert CPP_GOLDEN[:8] == struct.pack(">Q", MOCAP_FINGERPRINT)
    assert encode_mocap_frame(frame()) == CPP_GOLDEN
    assert decode_mocap_frame(CPP_GOLDEN, received_monotonic_ns=123) == replace(
        frame(), received_monotonic_ns=123)
    assert frame().encode() == CPP_GOLDEN
    assert MocapFrame.decode(CPP_GOLDEN, received_monotonic_ns=123).index == 137


def test_original_cpp_encoder_and_decoder(tmp_path):
    default = (Path(__file__).resolve().parents[3] /
               "loong_ctrl_loco_plugin/plans/plan_teleop_wbc")
    upstream = Path(os.environ.get("OPENLOONG_TELE_WBC_SOURCE", default))
    protocol = upstream / "protocol"
    compiler = shutil.which("c++")
    if not compiler or not (protocol / "include/linglong_lcm/MocapFrame.hpp").is_file():
        pytest.skip("C++ compiler and original header unavailable; permanent C++ golden remains checked")
    source = tmp_path / "mocap_fixture.cpp"
    executable = tmp_path / "mocap_fixture"
    source.write_text(CPP_FIXTURE)
    subprocess.run([compiler, "-std=c++11", "-I", str(protocol / "include"),
                    "-I", str(protocol / "third_party/lcm/include"), str(source),
                    "-o", str(executable)], check=True, capture_output=True)
    original = subprocess.run([str(executable)], check=True, capture_output=True).stdout
    assert original == CPP_GOLDEN
    assert decode_mocap_frame(original, received_monotonic_ns=123) == replace(
        frame(), received_monotonic_ns=123)
    decoded = subprocess.run([str(executable), "decode"], input=frame().encode(),
                             check=True, capture_output=True).stdout
    assert decoded == CPP_GOLDEN


def test_immutable_owned_vectors_and_original_joint_pose_mapping():
    joints = list(frame().joint_pos)
    item = frame(joint_pos=joints, body_quat_w=(2, 0, 0, 0))
    joints[12] = 99
    assert item.upper_joints == tuple(i / 16 for i in range(12, 26))
    assert item.sequence == 137
    assert (item.joint_pos_length, item.joint_vel_length,
            item.left_hand_length, item.right_hand_length) == (26, 3, 21, 14)
    assert item.pelvis.position == (0.25, -0.5, 1)
    assert item.left_wrist.position == (0.5, -1, 2)
    assert item.right_wrist.position == (-0.5, 1, -2)
    assert item.head.position == (0.75, -1.5, 3)
    assert item.left_wrist.quaternion == (0, 1, 0, 0)
    assert item.right_wrist.quaternion == (0, 0, 0, 1)
    assert item.raw_wbc_valid and item.head_valid
    assert replace(item, received_monotonic_ns=5).encode() == item.encode()
    with pytest.raises(FrozenInstanceError):
        item.index = 3
    with pytest.raises(TypeError):
        item.joint_pos[0] = 3


def test_optional_pose_data_never_creates_an_identity_from_missing_input():
    item = frame(left_hand=(), right_hand=(), joint_vel=())
    assert item.pelvis is item.left_wrist is item.right_wrist is item.head is None
    assert not item.raw_wbc_valid and not item.head_valid
    assert decode_mocap_frame(item.encode()).upper_joints == item.upper_joints
    partial = frame(left_hand=frame().left_hand[:10], right_hand=())
    assert partial.pelvis is not None
    assert partial.left_wrist is partial.head is None


def test_exact_packet_size_boundary():
    item = frame(joint_vel=(0,) * 940)
    assert len(item.encode()) == MAX_PACKET_BYTES
    assert decode_mocap_frame(item.encode()).joint_vel == item.joint_vel
    with pytest.raises(MocapDecodeError, match="4096"):
        replace(item, joint_vel=(0,) * 941)


@pytest.mark.parametrize("field,value", [
    ("index", True), ("index", 2**31), ("tracking_phase", -(2**31)-1),
    ("joint_pos", (0,) * 25), ("joint_pos", (0,) * 1002),
    ("joint_vel", (0,) * 950), ("body_pos_w", (0, 0)),
    ("body_quat_w", (1, 0, float("nan"), 0)),
    ("body_lin_vel_w", (0, float("inf"), 0)),
    ("left_gripper_deg", float("nan")), ("right_gripper_deg", 1e39),
    ("joint_vel", (False,)), ("joint_vel", "123"),
    ("received_monotonic_ns", -1),
])
def test_constructor_rejects_invalid_frames(field, value):
    with pytest.raises(MocapDecodeError):
        frame(**{field: value})


def _patched(payload, offset, fmt, value):
    data = bytearray(payload)
    struct.pack_into(fmt, data, offset, value)
    return data


@pytest.mark.parametrize("length", [-1, 2**31 - 1, 1002])
@pytest.mark.parametrize("offset", [64, 172, 188, 276])
def test_decode_rejects_each_invalid_length_before_allocating(length, offset):
    with pytest.raises(MocapDecodeError, match="length"):
        decode_mocap_frame(_patched(CPP_GOLDEN, offset, ">i", length))


@pytest.mark.parametrize("payload", [b"", b"not an LCM packet", b"\0" * 92,
                                      b"\0" * (MAX_PACKET_BYTES + 1)])
def test_invalid_packet_sizes_and_hash(payload):
    with pytest.raises(MocapDecodeError):
        decode_mocap_frame(payload)


def test_every_truncation_and_trailing_bytes_are_rejected():
    for end in range(len(CPP_GOLDEN)):
        with pytest.raises(MocapDecodeError):
            decode_mocap_frame(CPP_GOLDEN[:end])
    with pytest.raises(MocapDecodeError):
        decode_mocap_frame(CPP_GOLDEN + b"\0")


@pytest.mark.parametrize("offset", [12, 24, 36, 52, 68, 176, 192, 280, 336, 340])
def test_nonfinite_in_all_float_fields_is_rejected(offset):
    with pytest.raises(MocapDecodeError, match="finite"):
        decode_mocap_frame(_patched(CPP_GOLDEN, offset, ">f", float("nan")))


@pytest.mark.parametrize("offset", [36, 204, 232, 260, 292, 320])
def test_invalid_raw_quaternion_preserves_joint_mode_packet_without_identity_fallback(offset):
    data = bytearray(CPP_GOLDEN)
    struct.pack_into(">4f", data, offset, 0, 0, 0, 0)
    item = decode_mocap_frame(data)
    assert item.upper_joints == frame().upper_joints
    assert item.encode() == data
    if offset == 204:
        assert item.pelvis is None
    elif offset == 232:
        assert item.left_wrist is None
    elif offset == 260:
        assert item.head is None
    elif offset == 320:
        assert item.right_wrist is None
    if offset in (204, 232, 292, 320):
        assert not item.raw_wbc_valid
    if offset in (204, 260):
        assert not item.head_valid

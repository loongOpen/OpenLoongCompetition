"""Exercise replay validation and pacing with a fake clock and no sockets."""

import json
import struct
from types import SimpleNamespace

import pytest

import openloong.trajectory as motion
from openloong.config import load_model_layout
from openloong.trajectory import ArmTrajectory, load_arm_trajectory, play_arm_trajectory, prepare_arm_trajectory


ZERO = (0.0,) * 14
ARM_IDS = tuple(range(14))
SETTINGS = {
    "lower_rad": (-0.5,) * 14, "upper_rad": (0.5,) * 14, "max_speed_rad_s": 1.0, "send_hz": 16.0,
}


def arm(first_axis):
    return (first_axis, *ZERO[1:])


@pytest.fixture
def playback(monkeypatch):
    now = 0.0
    schedule_delay = 0.0
    sent, samples, hold_markers = [], [], []

    def advance(seconds):
        nonlocal now
        now += seconds

    def sleep(seconds):
        advance(seconds + schedule_delay)

    def send(positions, **options):
        if len(sent) >= 1000:
            pytest.fail("replay never finished")
        sent.append((now, positions))
        hold_markers.append(options.get("hold_after"))

    monkeypatch.setattr(motion, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))

    def run(trajectory, *, delays=(), faults=(), stale=(), sleep_delay=0.0, initial=ZERO, later=None,
            arm_ids=ARM_IDS, settings=SETTINGS, **options):
        nonlocal schedule_delay
        schedule_delay = sleep_delay
        delays = iter(delays)
        faults = iter(faults)
        stale = iter(stale)
        position = initial

        def read_state():
            nonlocal position
            advance(next(delays, 0.0))
            q = position + (0.0,) * 17
            if later is not None:
                position = later
            return SimpleNamespace(plan_key=301, timestamp=now, q=q,
                                   driver_error=next(faults, (0,) * 31),
                                   source_stale=next(stale, False),
                                   imu=SimpleNamespace(rpy=(), gyro=(), acc=()))

        play_arm_trajectory(trajectory, arm_ids, settings, SimpleNamespace(read_state=read_state),
                            SimpleNamespace(send=send), (0.0, 0.0), on_sample=samples.append, **options)

    return SimpleNamespace(run=run, sent=sent, samples=samples, hold_markers=hold_markers)


@pytest.mark.parametrize(
    ("times", "end_position"),
    [
        pytest.param((0.0, 0.10, 1.0), 0.60, id="late-position-outside-limit"),
        pytest.param((0.0, 0.10, 0.11), 0.30, id="late-segment-too-fast"),
    ],
)
def test_entire_raw_plan_is_validated_before_first_send(playback, times, end_position):
    trajectory = ArmTrajectory(times, (ZERO, arm(0.1), arm(end_position)))
    with pytest.raises(ValueError):
        playback.run(trajectory)
    assert playback.sent == []
    assert playback.samples == []


@pytest.mark.parametrize(
    ("times", "positions"),
    [
        pytest.param((), (), id="empty"),
        pytest.param((0.0, 0.25), (ZERO,), id="frame-count-mismatch"),
        pytest.param((0.0, 0.25), (ZERO, ZERO[:13]), id="axis-count-mismatch"),
        pytest.param((0.0, 0.0), (ZERO, ZERO), id="duplicate-time"),
        pytest.param((0.25,), (ZERO,), id="nonzero-time-origin"),
        pytest.param((0.0, float("inf")), (ZERO, ZERO), id="infinite-time"),
        pytest.param((0.0, float("nan")), (ZERO, ZERO), id="nan-time"),
        pytest.param((0.0, 0.25), (ZERO, arm(float("nan"))), id="nan-target"),
        pytest.param((0.0, 0.25), (ZERO, arm(float("inf"))), id="infinite-target"),
    ],
)
def test_malformed_direct_plan_fails_without_sending(playback, times, positions):
    with pytest.raises(ValueError):
        playback.run(ArmTrajectory(times, positions))
    assert playback.sent == []
    assert playback.samples == []


def test_valid_raw_plan_is_accepted(playback):
    playback.run(ArmTrajectory((0.0, 0.125, 0.25), (ZERO, arm(0.10), ZERO)))
    assert [target[0] for _, target in playback.sent] == pytest.approx([0.0, 0.05, 0.10, 0.05, 0.0])
    assert playback.samples[-1]["playback_s"] == pytest.approx(0.25)


def test_normal_feedback_delay_fits_inside_each_send_interval(playback):
    trajectory = ArmTrajectory((0.0, 0.25), (ZERO, arm(0.10)))
    playback.run(trajectory, delays=(0.0,) + (0.010,) * 4)
    assert [stamp for stamp, _ in playback.sent] == pytest.approx([step / SETTINGS["send_hz"] for step in range(5)])


def test_intentional_hold_marks_only_the_terminal_packet(playback):
    trajectory = ArmTrajectory((0.0, 0.25), (ZERO, arm(0.10)))
    playback.run(trajectory, hold_final=True)
    assert playback.hold_markers == [None, None, None, None, True]


@pytest.mark.parametrize("healthy_first", [False, True])
def test_arm_driver_fault_aborts_before_sending_from_that_sample(playback, healthy_first):
    trajectory = ArmTrajectory((0.0, 0.25), (ZERO, arm(0.10)))
    healthy = (0,) * 31
    bad = (5,) + (0,) * 30
    faults = (healthy, bad) if healthy_first else (bad,)
    with pytest.raises(RuntimeError, match="arm joint 0 reported driver error 5"):
        playback.run(trajectory, faults=faults)
    assert len(playback.sent) == int(healthy_first)


def test_stalled_source_aborts_before_sending_from_that_sample(playback):
    trajectory = ArmTrajectory((0.0, 0.25), (ZERO, arm(0.10)))
    with pytest.raises(TimeoutError, match="source data stopped updating"):
        playback.run(trajectory, stale=(False, True))
    assert [target for _, target in playback.sent] == [ZERO]


def test_initial_feedback_at_float32_limit_uses_configured_bound(playback):
    bound = 0.10
    wire_bound = struct.unpack("<f", struct.pack("<f", bound))[0]
    assert wire_bound > bound
    settings = {**SETTINGS, "upper_rad": (bound, *SETTINGS["upper_rad"][1:])}
    playback.run(ArmTrajectory((0.0,), (arm(bound),)), initial=arm(wire_bound), settings=settings)
    assert [target for _, target in playback.sent] == [arm(bound)]


def test_initial_feedback_beyond_wire_limit_rejected(playback):
    bound = 0.10
    settings = {**SETTINGS, "upper_rad": (bound, *SETTINGS["upper_rad"][1:])}
    with pytest.raises(ValueError):
        playback.run(ArmTrajectory((0.0,), (arm(bound),)), initial=arm(bound + 0.0001), settings=settings)
    assert playback.sent == []


@pytest.mark.parametrize(
    ("delay", "options"),
    [
        pytest.param(0.50, {}, id="default-feedback-gap"),
        pytest.param(0.12, {"max_feedback_gap_s": 0.10}, id="explicit-feedback-gap"),
    ],
)
def test_long_feedback_gap_aborts_before_resuming(playback, delay, options):
    trajectory = ArmTrajectory((0.0, 0.25, 0.50), (ZERO, arm(0.20), ZERO))
    with pytest.raises(TimeoutError):
        playback.run(trajectory, delays=(0.0, delay), **options)
    assert [target for _, target in playback.sent] == [ZERO]
    assert [sample["playback_s"] for sample in playback.samples] == [0.0]


def test_long_scheduler_pause_aborts_without_a_second_packet(playback):
    trajectory = ArmTrajectory((0.0, 0.25, 0.50), (ZERO, arm(0.20), ZERO))
    with pytest.raises(TimeoutError):
        playback.run(trajectory, sleep_delay=0.50)
    assert [target for _, target in playback.sent] == [ZERO]
    assert [sample["playback_s"] for sample in playback.samples] == [0.0]


def test_short_feedback_gap_does_not_skip_the_middle_waypoint(playback):
    trajectory = ArmTrajectory((0.0, 0.25, 0.50), (ZERO, arm(0.20), ZERO))
    playback.run(trajectory, delays=(0.0, 0.09))
    wall_times, targets = zip(*playback.sent)
    assert wall_times[1] - wall_times[0] >= 0.09
    assert min(b - a for a, b in zip(wall_times, wall_times[1:])) >= 1 / SETTINGS["send_hz"] - 1e-12
    assert [target[0] for target in targets] == pytest.approx(
        [0.0, 0.05, 0.10, 0.15, 0.20, 0.15, 0.10, 0.05, 0.0]
    )
    assert [sample["playback_s"] for sample in playback.samples] == pytest.approx(
        [step / SETTINGS["send_hz"] for step in range(9)]
    )


def write_txt(path, rows):
    path.write_text("\n".join(" ".join(map(str, row)) for row in rows), encoding="utf-8")


@pytest.mark.parametrize("side,active,held", [
    ("left", slice(0, 7), slice(7, 14)),
    ("right", slice(7, 14), slice(0, 7)),
])
@pytest.mark.parametrize("tagged", [True, False], ids=["single-arm", "legacy"])
def test_txt_approach_and_replay_use_the_declared_arm(tmp_path, playback, side, active, held, tagged):
    initial, later = list(ZERO), list(ZERO)
    initial[held] = (0.06,) * 7
    later[held] = (0.18,) * 7
    first, last = list(ZERO), list(ZERO)
    first[active] = (0.125,) * 7
    last[active] = (0.25,) * 7
    txt = tmp_path / "arms.txt"
    write_txt(txt, (first, last))
    if tagged:
        txt.write_text(f"# openloong_moving_arm={side}\n" + txt.read_text(encoding="utf-8"), encoding="utf-8")

    source = load_arm_trajectory(txt, frame_period_s=0.1)
    planned = source.with_speed_limit(SETTINGS["max_speed_rad_s"])
    assert planned.duration_s > source.duration_s
    assert source.moving_arm == planned.moving_arm == (side if tagged else None)
    playback.run(planned, initial=tuple(initial), later=tuple(later))

    sent = tuple(target for _, target in playback.sent)
    assert sent[0] == pytest.approx(initial)
    assert sent[-1][active] == pytest.approx(last[active])
    if tagged:
        for target in sent:
            assert target[held] == pytest.approx(initial[held])
    else:
        assert sent[-1][held] == pytest.approx(last[held])


@pytest.mark.parametrize("turn", [0.1, -0.1])
def test_prepared_txt_replays_both_arms_and_reaches_last_frame(playback, tmp_path, turn):
    txt = tmp_path / "arms.txt"
    last_pose = (turn, *ZERO[1:7], -turn, *ZERO[8:])
    write_txt(txt, (ZERO, last_pose))
    _, planned, arm_ids, settings = prepare_arm_trajectory(txt)
    assert planned.moving_arm is None
    first, last = planned.positions_rad[0], planned.positions_rad[-1]
    playback.run(planned, initial=first, arm_ids=arm_ids, settings=settings)
    sent = tuple(target for _, target in playback.sent)
    assert sent[0] == first
    assert sent[-1] == last
    for arm_slice in (slice(0, 7), slice(7, 14)):
        assert any(target[arm_slice] != first[arm_slice] for target in sent)


def test_prepared_retiming_accepts_roundoff_at_speed_limit(tmp_path, playback):
    txt = tmp_path / "arms.txt"
    sidecar = tmp_path / "arms.json"
    rows = (ZERO, ZERO, arm(0.08))
    write_txt(txt, rows)
    names = load_model_layout("linglong_l_v2").groups["arms"]
    sidecar.write_text(json.dumps({
        "joint_names": names,
        "frames": [{"t_s": stamp, "q": row} for stamp, row in zip((0.0, 4.0, 4.01), rows)],
    }), encoding="utf-8")
    _, planned, arm_ids, settings = prepare_arm_trajectory(txt, timestamp_path=sidecar)

    assert planned.duration_s == pytest.approx(4.1)
    playback.run(planned, arm_ids=arm_ids, settings=settings)
    assert playback.sent[-1][1] == rows[-1]
    assert playback.samples[-1]["playback_s"] == pytest.approx(4.1)


def test_retimer_preserves_minimum_spacing_after_large_timestamp():
    source = ArmTrajectory((0.0, 60.0, 60.0 + 1e-8), (ZERO, ZERO, arm(8e-7)))
    planned = source.with_speed_limit(0.8)
    assert planned.times_s[-1] - planned.times_s[-2] >= 8e-7 / 0.8


def test_finite_period_must_produce_finite_timestamps(tmp_path):
    txt = tmp_path / "arms.txt"
    write_txt(txt, (ZERO, ZERO, ZERO))
    with pytest.raises(ValueError):
        load_arm_trajectory(txt, frame_period_s=1e308)


@pytest.mark.parametrize(
    "frames",
    [
        pytest.param(None, id="null-frame-array"),
        pytest.param([{"t_s": None, "q": ZERO}], id="null-timestamp"),
        pytest.param([{"t_s": -1e308, "q": ZERO}, {"t_s": 1e308, "q": ZERO}], id="relative-time-overflow"),
    ],
)
def test_invalid_sidecar_reports_value_error(tmp_path, frames):
    txt = tmp_path / "arms.txt"
    sidecar = tmp_path / "arms.json"
    write_txt(txt, (ZERO,) * (len(frames) if isinstance(frames, list) else 1))
    names = load_model_layout("linglong_l_v2").groups["arms"]
    sidecar.write_text(json.dumps({"joint_names": names, "frames": frames}), encoding="utf-8")

    with pytest.raises(ValueError):
        load_arm_trajectory(txt, timestamp_path=sidecar, joint_names=names)

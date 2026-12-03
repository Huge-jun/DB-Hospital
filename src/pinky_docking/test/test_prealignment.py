import math

from pinky_docking.prealignment import MarkerOdomPreAligner


def test_marker_requests_right_turn_and_odom_tracks_it():
    aligner = MarkerOdomPreAligner(settle_time=0.5)
    command = aligner.update(
        now=0.0,
        marker_yaw_error=math.radians(-18.0),
        odom_yaw=0.0,
        odom_yaw_rate=0.0,
    )
    assert command.angular_z < 0.0
    assert not command.complete
    assert math.isclose(
        aligner.target_odom_yaw, math.radians(-18.0), abs_tol=1e-9
    )


def test_alignment_finishes_only_after_odom_is_still():
    aligner = MarkerOdomPreAligner(settle_time=0.5)
    aligner.update(0.0, math.radians(-18.0), 0.0, 0.0)

    moving = aligner.update(
        1.0,
        math.radians(-1.0),
        math.radians(-17.0),
        math.radians(-5.0),
    )
    assert not moving.complete

    stopped = aligner.update(
        1.1,
        math.radians(-1.0),
        math.radians(-17.0),
        0.0,
    )
    assert stopped.angular_z == 0.0
    assert not stopped.complete

    complete = aligner.update(
        1.7,
        math.radians(-1.0),
        math.radians(-17.0),
        0.0,
    )
    assert complete.complete
    assert complete.angular_z == 0.0


def test_small_overshoot_commands_left_correction():
    aligner = MarkerOdomPreAligner(tolerance_deg=2.0, target_alpha=1.0)
    aligner.update(0.0, math.radians(-18.0), 0.0, 0.0)
    correction = aligner.update(
        1.0,
        math.radians(4.0),
        math.radians(-22.0),
        0.0,
    )
    assert correction.angular_z > 0.0

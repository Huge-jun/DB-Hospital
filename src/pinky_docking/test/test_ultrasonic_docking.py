from pinky_docking.ultrasonic_docking import (
    UltrasonicDockingConfig,
    UltrasonicDockingController,
    UltrasonicDockingObservation,
    UltrasonicDockingState,
)


def observation(distance, pixel_error=0.0, detected=True):
    return UltrasonicDockingObservation(
        ultrasonic_m=distance,
        ultrasonic_age=0.0,
        marker_detected=detected,
        marker_age=0.0,
        marker_center_x_px=331.25 + pixel_error,
        center_error_x_px=pixel_error,
        pose_quality=1.0,
        reprojection_error_px=0.2,
    )


def started_controller(**overrides):
    config = UltrasonicDockingConfig(**overrides)
    controller = UltrasonicDockingController(config)
    controller.start(0.0)
    return controller


def test_marker_position_does_not_steer_wheels():
    controller = started_controller()
    command = controller.update(observation(1.0, -100.0), 0.1)
    assert command.state == UltrasonicDockingState.REVERSE
    assert command.left_wheel_mps == command.right_wheel_mps == -0.008
    assert command.angular_z == 0.0


def test_opposite_marker_position_also_reverses_straight():
    controller = started_controller()
    command = controller.update(observation(1.0, 100.0), 0.1)
    assert command.state == UltrasonicDockingState.REVERSE
    assert command.left_wheel_mps == command.right_wheel_mps == -0.008
    assert command.angular_z == 0.0


def test_marker_is_required_before_reverse_starts():
    controller = started_controller()
    command = controller.update(observation(0.7, detected=False), 0.1)
    assert command.state == UltrasonicDockingState.WAIT_MARKER
    assert command.left_wheel_mps == command.right_wheel_mps == 0.0
    assert "ArUco ID 1" in command.reason


def test_marker_acquisition_is_latched_during_reverse():
    controller = started_controller()
    command = controller.update(observation(0.7, detected=True), 0.1)
    assert command.state == UltrasonicDockingState.REVERSE
    command = controller.update(observation(0.75, detected=False), 0.2)
    assert command.state == UltrasonicDockingState.REVERSE
    assert command.left_wheel_mps == command.right_wheel_mps == -0.008


def test_ultrasonic_target_finishes_docking():
    controller = started_controller(
        ultrasonic_target_m=0.800,
        ultrasonic_required_samples=2,
    )
    first = controller.update(observation(0.805, 0.0), 0.1)
    second = controller.update(observation(0.805, 0.0), 0.2)
    assert first.state == UltrasonicDockingState.REVERSE
    assert second.state == UltrasonicDockingState.DOCKED
    assert second.linear_x == 0.0


def test_below_ultrasonic_threshold_keeps_reversing():
    controller = started_controller(ultrasonic_required_samples=2)
    controller.update(observation(0.81), 0.1)
    command = controller.update(observation(0.79, detected=False), 0.2)
    assert command.state == UltrasonicDockingState.REVERSE
    assert command.left_wheel_mps == command.right_wheel_mps == -0.008

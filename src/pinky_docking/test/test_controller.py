import math

from pinky_docking.controller import (
    DockingConfig,
    DockingController,
    DockingMeasurement,
    DockingState,
)


def measurement(goal_x=0.5, goal_y=0.0, goal_yaw=0.0, **changes):
    values = {
        "detected": True,
        "goal_pose_valid": True,
        "goal_x": goal_x,
        "goal_y": goal_y,
        "goal_yaw_rad": goal_yaw,
        "error_x": goal_y,
        "error_z": goal_x,
        "marker_bearing_rad": -0.10,  # marker is right in every scenario
        "marker_base_x": 0.8,
        "marker_base_y": 0.0,
        "marker_edge_margin_ratio": 0.3,
        "pose_quality": 0.9,
        "reprojection_error_px": 0.3,
        "measurement_age": 0.0,
        "odom_x": 0.0,
        "odom_y": 0.0,
        "odom_yaw_rad": 0.0,
        "odom_age": 0.0,
    }
    values.update(changes)
    return DockingMeasurement(**values)


def command_for(dock_sensor_ready=False, dock_success=False, **changes):
    controller = DockingController(DockingConfig(motion_enabled=False))
    controller.start(0.0)
    return controller.update(
        measurement(**changes),
        0.1,
        dock_success=dock_success,
        dock_sensor_ready=dock_sensor_ready,
    )


def test_same_marker_image_side_does_not_determine_steering():
    straight = command_for(goal_x=0.5, goal_y=0.0, goal_yaw=0.0)
    goal_left = command_for(goal_x=0.5, goal_y=0.20, goal_yaw=0.0)
    goal_right = command_for(goal_x=0.5, goal_y=-0.20, goal_yaw=0.0)

    assert abs(straight.calculated_angular_z) < 1e-9
    assert goal_left.calculated_angular_z > 0.0
    assert goal_right.calculated_angular_z < 0.0


def test_longitudinal_priority_ignores_orientation_inside_lateral_corridor():
    facing_goal = command_for(goal_x=0.4, goal_y=0.0, goal_yaw=0.0)
    turned_left = command_for(
        goal_x=0.4, goal_y=0.0, goal_yaw=math.radians(20.0)
    )
    turned_right = command_for(
        goal_x=0.4, goal_y=0.0, goal_yaw=math.radians(-20.0)
    )
    assert abs(facing_goal.calculated_angular_z) < 1e-9
    assert abs(turned_left.calculated_angular_z) < 1e-9
    assert abs(turned_right.calculated_angular_z) < 1e-9
    assert turned_left.calculated_linear_x > 0.0
    assert turned_right.calculated_linear_x > 0.0


def test_marker_loss_continues_then_actively_searches_instead_of_stopping():
    controller = DockingController(
        DockingConfig(motion_enabled=False, odom_only_timeout=0.6)
    )
    controller.start(0.0)
    controller.update(measurement(goal_x=0.5), 0.1)
    short_loss = controller.update(
        measurement(
            detected=False,
            goal_pose_valid=False,
            odom_x=0.1,
            measurement_age=0.1,
        ),
        0.3,
    )
    assert short_loss.calculated_linear_x > 0.0
    assert math.isclose(controller.last_relative_goal[0], 0.4, abs_tol=1e-9)

    long_loss = controller.update(
        measurement(
            detected=False,
            goal_pose_valid=False,
            odom_x=0.2,
            measurement_age=1.0,
        ),
        0.8,
    )
    assert long_loss.state == DockingState.RECOVER_MARKER
    assert long_loss.calculated_linear_x == 0.0
    assert long_loss.calculated_angular_z != 0.0


def test_recovery_turns_toward_odom_predicted_marker_and_reacquires():
    controller = DockingController(
        DockingConfig(motion_enabled=False, odom_only_timeout=0.5)
    )
    controller.start(0.0)
    controller.update(
        measurement(marker_base_x=0.8, marker_base_y=-0.3),
        0.1,
    )
    recovery = controller.update(
        measurement(detected=False, goal_pose_valid=False),
        0.8,
    )
    assert recovery.state == DockingState.RECOVER_MARKER
    assert recovery.calculated_angular_z < 0.0

    reacquired = controller.update(
        measurement(marker_base_x=0.8, marker_base_y=-0.2),
        0.9,
    )
    assert reacquired.state == DockingState.FORWARD_APPROACH
    assert reacquired.calculated_linear_x > 0.0


def test_marker_recovery_uses_docking_timeout_not_short_loss_timeout():
    controller = DockingController(
        DockingConfig(
            motion_enabled=False,
            odom_only_timeout=0.5,
            docking_timeout=120.0,
        )
    )
    controller.start(0.0)
    controller.update(measurement(), 0.1)
    still_searching = controller.update(
        measurement(detected=False, goal_pose_valid=False),
        20.0,
    )
    assert still_searching.state == DockingState.RECOVER_MARKER
    timed_out = controller.update(
        measurement(detected=False, goal_pose_valid=False),
        121.0,
    )
    assert timed_out.state == DockingState.FAILED


def test_low_quality_pose_cannot_initialize_motion():
    controller = DockingController(DockingConfig(motion_enabled=True))
    controller.start(0.0)
    command = controller.update(measurement(pose_quality=0.01), 0.1)
    assert command.state == DockingState.SEARCH_MARKER
    assert command.linear_x == 0.0


def test_ten_millimeter_target_starts_slow_infrared_reverse():
    command = command_for(
        dock_sensor_ready=True,
        goal_x=0.01,
        goal_y=0.002,
        goal_yaw=math.radians(1.0),
    )
    assert command.state == DockingState.INFRARED_APPROACH
    assert math.isclose(command.calculated_linear_x, -0.008, abs_tol=1e-9)
    assert command.calculated_angular_z == 0.0


def test_infrared_reverse_starts_only_inside_ten_millimeters():
    inside = command_for(
        dock_sensor_ready=True, goal_x=0.009, goal_y=0.0, goal_yaw=0.0
    )
    outside = command_for(
        dock_sensor_ready=True, goal_x=0.011, goal_y=0.0, goal_yaw=0.0
    )

    assert inside.state == DockingState.INFRARED_APPROACH
    assert inside.calculated_linear_x < 0.0
    assert outside.state == DockingState.FINAL_APPROACH
    assert outside.calculated_linear_x > 0.0


def test_infrared_approach_continues_until_tape_is_detected():
    controller = DockingController(DockingConfig(motion_enabled=False))
    controller.start(0.0)
    reverse = controller.update(
        measurement(goal_x=0.009), 0.1, dock_sensor_ready=True
    )
    assert reverse.state == DockingState.INFRARED_APPROACH

    still_reversing = controller.update(
        measurement(detected=False, goal_pose_valid=False, odom_x=-0.01),
        0.2,
        dock_sensor_ready=True,
    )
    assert still_reversing.state == DockingState.INFRARED_APPROACH
    assert still_reversing.calculated_linear_x < 0.0

    docked = controller.update(
        measurement(detected=False, goal_pose_valid=False, odom_x=-0.02),
        0.3,
        dock_success=True,
        dock_sensor_ready=True,
    )
    assert docked.state == DockingState.DOCKED
    assert docked.calculated_linear_x == 0.0


def test_legitimate_rotation_beyond_old_25_degree_limit_keeps_running():
    controller = DockingController(
        DockingConfig(motion_enabled=False, rotation_stall_timeout=3.0)
    )
    controller.start(0.0)
    world_goal_x = 0.1
    world_goal_y = 1.0
    command = None
    for index, yaw_deg in enumerate((0.0, 10.0, 20.0, 30.0, 40.0), start=1):
        yaw = math.radians(yaw_deg)
        relative_x = math.cos(yaw) * world_goal_x + math.sin(yaw) * world_goal_y
        relative_y = -math.sin(yaw) * world_goal_x + math.cos(yaw) * world_goal_y
        command = controller.update(
            measurement(
                goal_x=relative_x,
                goal_y=relative_y,
                goal_yaw=-yaw,
                marker_bearing_rad=0.0,
                marker_base_x=0.8,
                marker_base_y=0.0,
                odom_yaw_rad=yaw,
            ),
            index * 0.5,
        )
        assert command.state != DockingState.FAILED
    assert command.calculated_angular_z > 0.0


def test_rotation_watchdog_fails_only_when_odom_does_not_move():
    controller = DockingController(
        DockingConfig(motion_enabled=False, rotation_stall_timeout=3.0)
    )
    controller.start(0.0)
    rotating = measurement(goal_x=0.1, goal_y=1.0, marker_bearing_rad=0.0)
    assert controller.update(rotating, 0.1).state == DockingState.ALIGN
    assert controller.update(rotating, 2.0).state == DockingState.ALIGN
    stalled = controller.update(rotating, 3.2)
    assert stalled.state == DockingState.FAILED
    assert "stall" in stalled.reason

    # FAILED is terminal until start() is explicitly called again.  The old
    # behavior silently returned to ALIGN while the ROS node had already
    # disabled /cmd_vel output.
    latched = controller.update(rotating, 3.3)
    assert latched.state == DockingState.FAILED
    assert latched.calculated_linear_x == 0.0
    assert latched.calculated_angular_z == 0.0


def test_marker_outside_forward_corridor_rotates_without_front_back_motion():
    """Do not create the forward/reverse oscillation seen in the 17:44 run."""
    command = command_for(
        goal_x=-0.026,
        goal_y=-0.070,
        goal_yaw=math.radians(-14.8),
        marker_bearing_rad=math.radians(-21.4),
        marker_edge_margin_ratio=0.10,
        marker_base_x=0.8,
        marker_base_y=-0.31,
    )

    assert command.state == DockingState.ALIGN
    assert command.calculated_linear_x == 0.0
    assert command.calculated_angular_z <= -0.04


def test_latest_start_pose_reverses_straight_when_marker_is_centered():
    command = command_for(
        goal_x=-0.178,
        goal_y=+0.264,
        goal_yaw=math.radians(-19.1),
        error_z=-0.178,
        error_x=-0.023,
        marker_bearing_rad=math.radians(-4.0),
    )

    assert command.state == DockingState.REVERSE_RECOVERY
    assert command.calculated_linear_x < 0.0
    assert command.calculated_angular_z == 0.0


def test_depth_completion_does_not_restart_lateral_maneuver_inside_corridor():
    command = command_for(
        dock_sensor_ready=True,
        goal_x=-0.01,
        goal_y=+0.20,
        goal_yaw=math.radians(18.0),
        error_z=-0.01,
        error_x=+0.03,
        marker_bearing_rad=math.radians(4.0),
    )

    assert command.state == DockingState.INFRARED_APPROACH
    assert command.calculated_linear_x < 0.0
    assert command.calculated_angular_z == 0.0


def test_nonzero_rotation_is_never_below_drive_deadband():
    command = command_for(
        goal_x=0.0,
        goal_y=0.0,
        goal_yaw=math.radians(3.1),
        error_x=0.10,
    )
    assert command.state == DockingState.ALIGN
    assert abs(command.calculated_angular_z) >= 0.04


def test_replay_latest_robot_log_uses_opposite_corrective_turn():
    """Replay the 17:14 run after correcting the physical camera roll.

    The old transform produced x=-0.203, y=-0.284, yaw=+16.7deg and commanded
    +0.15rad/s while observed bearing worsened from +0.8 to +23.3deg. The
    corrected camera roll mirrors lateral/yaw components and must command the
    empirically corrective negative rotation.
    """
    command = command_for(
        goal_x=-0.203,
        goal_y=+0.284,
        goal_yaw=math.radians(-16.7),
        marker_bearing_rad=math.radians(-0.8),
        marker_base_x=0.84,
        marker_base_y=-0.012,
    )
    assert command.state == DockingState.ALIGN
    assert command.calculated_angular_z < 0.0

    edge_command = command_for(
        goal_x=-0.134,
        goal_y=+0.245,
        goal_yaw=math.radians(-27.2),
        marker_bearing_rad=math.radians(-23.3),
        marker_edge_margin_ratio=0.03,
        marker_base_x=0.77,
        marker_base_y=-0.33,
    )
    assert edge_command.calculated_angular_z < 0.0

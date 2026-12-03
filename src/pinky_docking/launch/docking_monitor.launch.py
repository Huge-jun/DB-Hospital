"""Launch automatic Nav2 approach and active ArUco docking control."""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="pinky_sensor_adc",
                executable="main_node",
                name="docking_ir_sensor",
                output="screen",
            ),
            Node(
                package="pinky_docking",
                executable="aruco_tracker",
                name="aruco_docking_tracker",
                output="screen",
                parameters=[
                    {
                        "start_active": False,
                        "image_topic": "/camera/image_raw",
                        "image_timeout": 1.0,
                        "filter_size": 5,
                        "reacquire_frames": 3,
                        "min_marker_area_px2": 200.0,
                        "max_reprojection_error_px": 3.0,
                        "min_pose_quality": 0.15,
                    }
                ],
            ),
            Node(
                package="pinky_docking",
                executable="docking_controller",
                name="docking_controller",
                output="screen",
                parameters=[
                    {
                        "motion_enabled": True,
                        "marker_id": 1,
                        "command_topic": "/cmd_vel_nav",
                        "ultrasonic_topic": "/us_sensor/range",
                        "ultrasonic_filter_size": 5,
                        "ultrasonic_target_m": 0.875,
                        "ultrasonic_required_samples": 3,
                        "ultrasonic_timeout": 0.50,
                        "marker_timeout": 0.50,
                        "marker_reference_x_px": 331.25,
                        "reverse_speed_mps": 0.008,
                        "min_pose_quality": 0.15,
                        "max_reprojection_error_px": 3.0,
                        "docking_timeout": 120.0,
                        "calibration_log_path":
                            "~/.ros/pinky_docking/ultrasonic_alignment.csv",
                    }
                ],
            ),
            Node(
                package="pinky_docking",
                executable="nav_docking_coordinator",
                name="nav_docking_coordinator",
                output="screen",
                parameters=[
                    {
                        "target_x": 1.382,
                        "target_y": 0.152,
                        "target_orientation_x": 0.0,
                        "target_orientation_y": 0.0,
                        "target_orientation_z": 0.7071068,
                        "target_orientation_w": 0.7071068,
                    }
                ],
            ),
        ]
    )

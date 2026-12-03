"""ROS 2 node for ArUco-screen and ultrasonic reverse docking."""

from __future__ import annotations

import csv
from collections import deque
import math
from pathlib import Path
import statistics

from geometry_msgs.msg import Twist, TwistStamped
from pinky_interfaces.msg import DockingArucoError
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Range
from std_msgs.msg import String
from std_srvs.srv import Trigger

from .ultrasonic_docking import (
    UltrasonicDockingConfig,
    UltrasonicDockingController,
    UltrasonicDockingObservation,
)


class DockingControllerNode(Node):
    """Reverse straight after ArUco acquisition to the ultrasonic target."""

    PARAMETER_DEFAULTS = {
        "update_rate": 10.0,
        "motion_enabled": True,
        "command_topic": "/cmd_vel_nav",
        "ultrasonic_topic": "/us_sensor/range",
        "marker_id": 1,
        "ultrasonic_filter_size": 5,
        "ultrasonic_target_m": 0.875,
        "ultrasonic_required_samples": 3,
        "ultrasonic_timeout": 0.50,
        "marker_timeout": 0.50,
        "docking_timeout": 120.0,
        "marker_reference_x_px": 331.25,
        "reverse_speed_mps": 0.008,
        "min_pose_quality": 0.15,
        "max_reprojection_error_px": 3.0,
        "candidate_frame_id": "base_link",
        "calibration_log_path": "~/.ros/pinky_docking/ultrasonic_alignment.csv",
    }

    CSV_FIELDS = (
        "session_id",
        "ros_time_s",
        "state",
        "ultrasonic_raw_m",
        "ultrasonic_filtered_m",
        "ultrasonic_age_s",
        "marker_detected",
        "marker_age_s",
        "marker_center_x_px",
        "marker_reference_x_px",
        "pixel_error_x_px",
        "pose_quality",
        "reprojection_error_px",
        "bearing_deg",
        "lateral_error_m",
        "distance_scale",
        "wheel_travel_m",
        "pulse_duration_s",
        "left_wheel_mps",
        "right_wheel_mps",
        "linear_x",
        "angular_z",
        "reason",
    )

    def __init__(self) -> None:
        super().__init__("docking_controller")
        for name, default in self.PARAMETER_DEFAULTS.items():
            self.declare_parameter(name, default)

        update_rate = float(self._parameter("update_rate"))
        filter_size = int(self._parameter("ultrasonic_filter_size"))
        if update_rate <= 0.0 or filter_size <= 0:
            raise ValueError("update_rate와 ultrasonic_filter_size는 0보다 커야 합니다.")

        config_fields = UltrasonicDockingConfig.__dataclass_fields__
        config = UltrasonicDockingConfig(
            **{
                name: self._parameter(name)
                for name in config_fields
                if name in self.PARAMETER_DEFAULTS
            }
        )
        config.validate()
        self._controller = UltrasonicDockingController(config)
        self._motion_enabled = bool(self._parameter("motion_enabled"))
        self._command_topic = str(self._parameter("command_topic"))
        self._candidate_frame_id = str(self._parameter("candidate_frame_id"))
        self._marker_reference_x = float(self._parameter("marker_reference_x_px"))
        self._ultrasonic_values: deque[float] = deque(maxlen=filter_size)
        self._ultrasonic_raw: float | None = None
        self._ultrasonic_received_at: float | None = None
        self._latest_marker: DockingArucoError | None = None
        self._command_active = False
        self._stop_cycles_remaining = 0
        self._last_report: tuple[str, str] | None = None
        self._session_id = "not_started"

        self._csv_file, self._csv_writer, self._csv_path = self._open_csv_log()

        self._state_publisher = self.create_publisher(String, "/docking/state", 10)
        self._diagnostics_publisher = self.create_publisher(
            String, "/docking/diagnostics", 10
        )
        self._candidate_publisher = self.create_publisher(
            TwistStamped, "/docking/candidate_velocity", 10
        )
        self._command_publisher = self.create_publisher(
            Twist, self._command_topic, 10
        )
        self._marker_subscription = self.create_subscription(
            DockingArucoError,
            "/docking/aruco_error",
            self._marker_callback,
            10,
        )
        self._ultrasonic_subscription = self.create_subscription(
            Range,
            str(self._parameter("ultrasonic_topic")),
            self._ultrasonic_callback,
            20,
        )
        self._start_service = self.create_service(
            Trigger, "/docking/start", self._start_callback
        )
        self._cancel_service = self.create_service(
            Trigger, "/docking/cancel", self._cancel_callback
        )
        self._timer = self.create_timer(1.0 / update_rate, self._update)
        self.get_logger().info(
            f"Straight reverse docking ready: ArUco ID {config.marker_id} "
            "start gate, "
            f"ultrasonic threshold={config.ultrasonic_target_m:.2f} m, "
            f"log={self._csv_path}"
        )

    def _parameter(self, name: str):
        return self.get_parameter(name).value

    def _open_csv_log(self):
        path = Path(str(self._parameter("calibration_log_path"))).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        file_exists = path.exists() and path.stat().st_size > 0
        stream = path.open("a", encoding="utf-8", newline="")
        writer = csv.DictWriter(stream, fieldnames=self.CSV_FIELDS)
        if not file_exists:
            writer.writeheader()
            stream.flush()
        return stream, writer, path

    def _marker_callback(self, message: DockingArucoError) -> None:
        self._latest_marker = message

    def _ultrasonic_callback(self, message: Range) -> None:
        value = float(message.range)
        if (
            not math.isfinite(value)
            or value < float(message.min_range)
            or value > float(message.max_range)
        ):
            self.get_logger().warning(
                f"유효 범위를 벗어난 초음파 값 제외: {value}",
                throttle_duration_sec=1.0,
            )
            return
        self._ultrasonic_raw = value
        self._ultrasonic_values.append(value)
        self._ultrasonic_received_at = self.get_clock().now().nanoseconds / 1e9

    def _start_callback(self, request, response):
        del request
        now = self.get_clock().now().nanoseconds / 1e9
        self._session_id = str(int(now * 1e9))
        self._ultrasonic_values.clear()
        self._ultrasonic_raw = None
        self._ultrasonic_received_at = None
        self._latest_marker = None
        command = self._controller.start(now)
        self._command_active = True
        self._stop_cycles_remaining = 0
        self._last_report = None
        response.success = True
        response.message = (
            f"{command.reason} motion_enabled={self._motion_enabled}, "
            f"command_topic={self._command_topic}, log={self._csv_path}"
        )
        self.get_logger().info(response.message)
        return response

    def _cancel_callback(self, request, response):
        del request
        command = self._controller.cancel()
        self._command_active = False
        self._stop_cycles_remaining = 5
        self._last_report = None
        response.success = True
        response.message = command.reason
        self.get_logger().info(command.reason)
        return response

    def _update(self) -> None:
        now_stamp = self.get_clock().now()
        now = now_stamp.nanoseconds / 1e9
        observation = self._observation(now)
        command = self._controller.update(observation, now)

        state_message = String()
        state_message.data = command.state.value
        self._state_publisher.publish(state_message)

        diagnostic_message = String()
        diagnostic_message.data = (
            f"state={command.state.value};"
            f"ultrasonic_m={observation.ultrasonic_m};"
            f"marker_center_x_px={observation.marker_center_x_px:.2f};"
            f"reference_x_px={self._marker_reference_x:.2f};"
            f"pixel_error_x_px={observation.center_error_x_px:+.2f};"
            f"lateral_error_m={command.lateral_error_m:+.4f};"
            f"bearing_deg={math.degrees(command.bearing_rad):+.2f};"
            f"distance_scale={command.distance_scale:.3f};"
            f"wheel_travel_m={command.wheel_travel_m:.5f};"
            f"pulse_duration_s={command.pulse_duration_s:.3f};"
            f"left_wheel_mps={command.left_wheel_mps:+.4f};"
            f"right_wheel_mps={command.right_wheel_mps:+.4f};"
            f"reason={command.reason}"
        )
        self._diagnostics_publisher.publish(diagnostic_message)

        candidate = TwistStamped()
        candidate.header.stamp = now_stamp.to_msg()
        candidate.header.frame_id = self._candidate_frame_id
        candidate.twist.linear.x = command.linear_x
        candidate.twist.angular.z = command.angular_z
        self._candidate_publisher.publish(candidate)

        if self._command_active and self._motion_enabled:
            self._publish_command(command.linear_x, command.angular_z)
            if command.state.value in ("DOCKED", "FAILED"):
                self._command_active = False
                self._stop_cycles_remaining = 5
        elif self._stop_cycles_remaining > 0:
            self._publish_command(0.0, 0.0)
            self._stop_cycles_remaining -= 1

        self._write_csv(now, observation, command)
        report = (command.state.value, command.reason)
        if report != self._last_report:
            self.get_logger().info(diagnostic_message.data)
            self._last_report = report

    def _observation(self, now: float) -> UltrasonicDockingObservation:
        distance = (
            statistics.median(self._ultrasonic_values)
            if self._ultrasonic_values
            else None
        )
        ultrasonic_age = (
            math.inf
            if self._ultrasonic_received_at is None
            else max(0.0, now - self._ultrasonic_received_at)
        )
        marker = self._latest_marker
        if marker is None:
            return UltrasonicDockingObservation(
                distance, ultrasonic_age, False, math.inf, 0.0, 0.0, 0.0, math.inf
            )
        stamp = marker.header.stamp.sec + marker.header.stamp.nanosec / 1e9
        center_x = float(marker.marker_center_x_px)
        return UltrasonicDockingObservation(
            ultrasonic_m=distance,
            ultrasonic_age=ultrasonic_age,
            marker_detected=bool(marker.detected),
            marker_age=max(0.0, now - stamp),
            marker_center_x_px=center_x,
            center_error_x_px=center_x - self._marker_reference_x,
            pose_quality=float(marker.pose_quality),
            reprojection_error_px=float(marker.reprojection_error_px),
        )

    def _write_csv(self, now, observation, command) -> None:
        self._csv_writer.writerow(
            {
                "session_id": self._session_id,
                "ros_time_s": f"{now:.9f}",
                "state": command.state.value,
                "ultrasonic_raw_m": self._ultrasonic_raw,
                "ultrasonic_filtered_m": observation.ultrasonic_m,
                "ultrasonic_age_s": observation.ultrasonic_age,
                "marker_detected": observation.marker_detected,
                "marker_age_s": observation.marker_age,
                "marker_center_x_px": observation.marker_center_x_px,
                "marker_reference_x_px": self._marker_reference_x,
                "pixel_error_x_px": observation.center_error_x_px,
                "pose_quality": observation.pose_quality,
                "reprojection_error_px": observation.reprojection_error_px,
                "bearing_deg": math.degrees(command.bearing_rad),
                "lateral_error_m": command.lateral_error_m,
                "distance_scale": command.distance_scale,
                "wheel_travel_m": command.wheel_travel_m,
                "pulse_duration_s": command.pulse_duration_s,
                "left_wheel_mps": command.left_wheel_mps,
                "right_wheel_mps": command.right_wheel_mps,
                "linear_x": command.linear_x,
                "angular_z": command.angular_z,
                "reason": command.reason,
            }
        )
        self._csv_file.flush()

    def _publish_command(self, linear_x: float, angular_z: float) -> None:
        command = Twist()
        command.linear.x = linear_x
        command.angular.z = angular_z
        self._command_publisher.publish(command)

    def destroy_node(self):
        if hasattr(self, "_command_publisher"):
            self._publish_command(0.0, 0.0)
        if hasattr(self, "_csv_file") and not self._csv_file.closed:
            self._csv_file.close()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = DockingControllerNode()
        rclpy.spin(node)
    except ValueError as exc:
        if node is not None:
            node.get_logger().fatal(str(exc))
        else:
            print(f"Docking controller 시작 실패: {exc}")
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

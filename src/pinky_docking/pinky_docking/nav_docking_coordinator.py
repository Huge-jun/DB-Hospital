"""Navigate to the staging pose, then start camera-based visual docking."""

from __future__ import annotations

import math

from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

def normalize_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def quaternion_yaw(rotation) -> float:
    siny_cosp = 2.0 * (rotation.w * rotation.z + rotation.x * rotation.y)
    cosy_cosp = 1.0 - 2.0 * (rotation.y * rotation.y + rotation.z * rotation.z)
    return math.atan2(siny_cosp, cosy_cosp)


class NavDockingCoordinator(Node):
    """Send the Nav2 staging goal and chain it to visual docking."""

    def __init__(self) -> None:
        super().__init__("nav_docking_coordinator")
        self.declare_parameter("target_x", 1.382)
        self.declare_parameter("target_y", 0.152)
        self.declare_parameter("target_orientation_x", 0.0)
        self.declare_parameter("target_orientation_y", 0.0)
        self.declare_parameter("target_orientation_z", 0.7071068)
        self.declare_parameter("target_orientation_w", 0.7071068)
        self.declare_parameter("position_tolerance", 0.10)
        self.declare_parameter("yaw_tolerance_deg", 10.0)
        self.declare_parameter("settle_time", 1.0)
        self.declare_parameter("start_timeout", 10.0)
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("base_frame", "base_link")

        self._target_x = float(self.get_parameter("target_x").value)
        self._target_y = float(self.get_parameter("target_y").value)
        orientation = tuple(
            float(self.get_parameter(f"target_orientation_{axis}").value)
            for axis in ("x", "y", "z", "w")
        )
        orientation_norm = math.sqrt(sum(value * value for value in orientation))
        if orientation_norm <= 1e-9:
            raise ValueError("목표 orientation quaternion은 0일 수 없습니다.")
        self._target_orientation = tuple(
            value / orientation_norm for value in orientation
        )
        qx, qy, qz, qw = self._target_orientation
        self._target_yaw = math.atan2(
            2.0 * (qw * qz + qx * qy),
            1.0 - 2.0 * (qy * qy + qz * qz),
        )
        self._position_tolerance = float(
            self.get_parameter("position_tolerance").value
        )
        self._yaw_tolerance = math.radians(
            float(self.get_parameter("yaw_tolerance_deg").value)
        )
        self._settle_time = float(self.get_parameter("settle_time").value)
        self._start_timeout = float(self.get_parameter("start_timeout").value)
        self._map_frame = str(self.get_parameter("map_frame").value)
        self._base_frame = str(self.get_parameter("base_frame").value)
        self._validate_parameters()

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(
            self._tf_buffer, self, spin_thread=False
        )
        self._nav_client = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        self._tracker_start_client = self.create_client(
            Trigger, "/docking/tracker/start"
        )
        self._docking_start_client = self.create_client(
            Trigger, "/docking/start"
        )
        self._state_publisher = self.create_publisher(
            String, "/docking/coordinator_state", 10
        )
        self._docking_state_subscription = self.create_subscription(
            String,
            "/docking/state",
            self._docking_state_callback,
            10,
        )
        self._nav_goal_sent = False
        self._orientation_retry_sent = False
        self._pending_docking = False
        self._pending_not_before = 0.0
        self._pending_deadline = 0.0
        self._tracker_ready = False
        self._tracker_start_future = None
        self._docking_start_future = None
        self._coordinator_state = ""
        self._timer = self.create_timer(0.1, self._update)
        self._set_state("WAIT_LOCALIZATION")
        self.get_logger().info(
            "Automatic docking ready: Nav2 target "
            f"x={self._target_x:.3f}, y={self._target_y:.3f}, "
            f"yaw={math.degrees(self._target_yaw):.1f} deg, "
            "orientation="
            f"({qx:.7f}, {qy:.7f}, {qz:.7f}, {qw:.7f})"
        )

    def _validate_parameters(self) -> None:
        if self._position_tolerance <= 0.0 or self._yaw_tolerance <= 0.0:
            raise ValueError("위치 및 방향 허용 오차는 0보다 커야 합니다.")
        if self._settle_time < 0.0 or self._start_timeout <= 0.0:
            raise ValueError("settle_time은 0 이상, start_timeout은 0보다 커야 합니다.")

    def _update(self) -> None:
        if not self._nav_goal_sent:
            self._try_send_nav_goal()
            return
        if not self._pending_docking:
            return

        now = self.get_clock().now().nanoseconds / 1e9
        if now < self._pending_not_before:
            return
        if now > self._pending_deadline:
            self.get_logger().error(
                "Visual docking start aborted: pose or services were not ready."
            )
            self._pending_docking = False
            self._set_state("DOCKING_START_FAILED")
            return

        pose_error = self._pose_error()
        if pose_error is None:
            self._set_state("WAIT_TARGET_TF")
            return
        error_x, error_y, error_yaw = pose_error
        if (
            abs(error_x) > self._position_tolerance
            or abs(error_y) > self._position_tolerance
        ):
            self._set_state("WAIT_TARGET_POSE")
            return
        if not self._tracker_ready and abs(error_yaw) > self._yaw_tolerance:
            if not self._orientation_retry_sent:
                self.get_logger().warning(
                    "Nav2 도착 후 yaw 오차가 허용 범위를 벗어났습니다: "
                    f"error={math.degrees(error_yaw):+.2f} deg, "
                    f"limit=+/-{math.degrees(self._yaw_tolerance):.2f} deg. "
                    "동일한 orientation으로 목표를 한 번 더 전송합니다."
                )
                self._try_send_nav_goal(orientation_retry=True)
            else:
                self._set_state("WAIT_TARGET_YAW")
            return

        if not self._tracker_ready:
            self._try_start_tracker()
            return
        self._try_start_docking()

    def _try_send_nav_goal(self, orientation_retry: bool = False) -> None:
        if self._pose_error() is None:
            self._set_state("WAIT_LOCALIZATION")
            return
        if not self._nav_client.server_is_ready():
            self._set_state("WAIT_NAV_SERVER")
            return

        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = self._map_frame
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = self._target_x
        goal.pose.pose.position.y = self._target_y
        goal.pose.pose.position.z = 0.0
        qx, qy, qz, qw = self._target_orientation
        goal.pose.pose.orientation.x = qx
        goal.pose.pose.orientation.y = qy
        goal.pose.pose.orientation.z = qz
        goal.pose.pose.orientation.w = qw
        self._nav_goal_sent = True
        if orientation_retry:
            self._orientation_retry_sent = True
            self._pending_docking = False
            self._set_state("CORRECTING_ORIENTATION")
        else:
            self._set_state("NAVIGATING")
        future = self._nav_client.send_goal_async(
            goal, feedback_callback=self._nav_feedback
        )
        future.add_done_callback(
            lambda response_future: self._nav_goal_response(
                response_future, orientation_retry
            )
        )
        if orientation_retry:
            self.get_logger().info(
                "Orientation correction NavigateToPose goal sent once."
            )
        else:
            self.get_logger().info("NavigateToPose goal sent automatically.")

    def _nav_feedback(self, feedback_message) -> None:
        del feedback_message

    def _nav_goal_response(self, future, orientation_retry: bool = False) -> None:
        try:
            goal_handle = future.result()
        except Exception as exc:
            self.get_logger().error(f"NavigateToPose request failed: {exc}")
            self._set_state(
                "ORIENTATION_CORRECTION_FAILED"
                if orientation_retry else "NAV_FAILED"
            )
            return
        if not goal_handle.accepted:
            self.get_logger().error("NavigateToPose goal was rejected.")
            self._set_state(
                "ORIENTATION_CORRECTION_REJECTED"
                if orientation_retry else "NAV_REJECTED"
            )
            return
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(
            lambda nav_future: self._nav_result(nav_future, orientation_retry)
        )

    def _nav_result(self, future, orientation_retry: bool = False) -> None:
        try:
            wrapped_result = future.result()
        except Exception as exc:
            self.get_logger().error(f"NavigateToPose result failed: {exc}")
            self._set_state(
                "ORIENTATION_CORRECTION_FAILED"
                if orientation_retry else "NAV_FAILED"
            )
            return
        if wrapped_result.status != GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().error(
                f"NavigateToPose ended with status={wrapped_result.status}."
            )
            self._set_state(
                "ORIENTATION_CORRECTION_FAILED"
                if orientation_retry else "NAV_FAILED"
            )
            return
        now = self.get_clock().now().nanoseconds / 1e9
        self._pending_docking = True
        self._pending_not_before = now + self._settle_time
        self._pending_deadline = now + self._settle_time + self._start_timeout
        self._set_state("SETTLING")
        if orientation_retry:
            self.get_logger().info(
                "Orientation correction goal reached; checking docking pose again."
            )
        else:
            self.get_logger().info(
                "Nav2 target reached; waiting before opening the docking camera."
            )

    def _try_start_tracker(self) -> None:
        if self._tracker_start_future is not None:
            return
        if not self._tracker_start_client.service_is_ready():
            self._set_state("WAIT_TRACKER_SERVICE")
            return
        self._set_state("STARTING_TRACKER")
        self._tracker_start_future = self._tracker_start_client.call_async(
            Trigger.Request()
        )
        self._tracker_start_future.add_done_callback(self._tracker_response)

    def _tracker_response(self, future) -> None:
        self._tracker_start_future = None
        try:
            response = future.result()
        except Exception as exc:
            self.get_logger().error(f"ArUco tracker start service failed: {exc}")
            self._pending_docking = False
            self._set_state("TRACKER_FAILED")
            return
        if not response.success:
            self.get_logger().error(f"ArUco tracker start rejected: {response.message}")
            self._pending_docking = False
            self._set_state("TRACKER_FAILED")
            return
        self._tracker_ready = True
        self._set_state("TRACKER_READY")
        self.get_logger().info(response.message)

    def _try_start_docking(self) -> None:
        if self._docking_start_future is not None:
            return
        if not self._docking_start_client.service_is_ready():
            self._set_state("WAIT_DOCKING_SERVICE")
            return
        self._set_state("STARTING_DOCKING")
        self._docking_start_future = self._docking_start_client.call_async(
            Trigger.Request()
        )
        self._docking_start_future.add_done_callback(self._docking_response)
        self._pending_docking = False

    def _docking_response(self, future) -> None:
        self._docking_start_future = None
        try:
            response = future.result()
        except Exception as exc:
            self.get_logger().error(f"Docking start service failed: {exc}")
            self._set_state("DOCKING_START_FAILED")
            return
        if response.success:
            self.get_logger().info(f"Visual docking started: {response.message}")
            self._set_state("DOCKING")
        else:
            self.get_logger().error(f"Docking start rejected: {response.message}")
            self._set_state("DOCKING_START_FAILED")

    def _docking_state_callback(self, message: String) -> None:
        if self._coordinator_state != "DOCKING":
            return
        if message.data in ("ALIGNED", "DOCKED"):
            self._set_state(message.data)
        elif message.data == "FAILED":
            self._set_state("DOCKING_FAILED")

    def _pose_error(self) -> tuple[float, float, float] | None:
        try:
            transform = self._tf_buffer.lookup_transform(
                self._map_frame, self._base_frame, Time()
            )
        except TransformException:
            return None
        translation = transform.transform.translation
        yaw = quaternion_yaw(transform.transform.rotation)
        return (
            translation.x - self._target_x,
            translation.y - self._target_y,
            normalize_angle(yaw - self._target_yaw),
        )

    def _set_state(self, state: str) -> None:
        if state == self._coordinator_state:
            return
        self._coordinator_state = state
        message = String()
        message.data = state
        self._state_publisher.publish(message)
        self.get_logger().info(f"coordinator_state={state}")

def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = NavDockingCoordinator()
        rclpy.spin(node)
    except ValueError as exc:
        if node is not None:
            node.get_logger().fatal(str(exc))
        else:
            print(f"Nav docking coordinator 시작 실패: {exc}")
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

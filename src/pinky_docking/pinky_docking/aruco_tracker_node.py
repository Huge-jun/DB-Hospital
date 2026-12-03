"""ROS 2 node that publishes filtered ArUco docking errors."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import time

from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger

from pinky_interfaces.msg import DockingArucoError

from .aruco_detector import MarkerDetector, load_calibration
from .tracking import filtered_pose_measurement, load_reference


class ArucoTrackerNode(Node):
    """Consume the shared camera topic and publish filtered marker errors."""

    def __init__(self) -> None:
        super().__init__("aruco_docking_tracker")
        share_directory = Path(get_package_share_directory("pinky_docking"))

        self.declare_parameter(
            "reference_file", str(share_directory / "config/docking_reference.yaml")
        )
        self.declare_parameter(
            "calibration_file",
            str(share_directory / "config/camera_calibration.yaml"),
        )
        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("image_timeout", 1.0)
        self.declare_parameter("fps", 10.0)
        self.declare_parameter("filter_size", 5)
        self.declare_parameter("reacquire_frames", 3)
        self.declare_parameter("lost_timeout", 0.5)
        self.declare_parameter("min_marker_area_px2", 200.0)
        self.declare_parameter("max_reprojection_error_px", 3.0)
        self.declare_parameter("min_pose_quality", 0.15)
        self.declare_parameter("frame_id", "camera_optical_frame")
        self.declare_parameter("start_active", False)

        reference_path = Path(
            self.get_parameter("reference_file").get_parameter_value().string_value
        )
        calibration_path = Path(
            self.get_parameter("calibration_file").get_parameter_value().string_value
        )
        self._fps = self.get_parameter("fps").value
        self._image_topic = str(self.get_parameter("image_topic").value)
        self._image_timeout = float(self.get_parameter("image_timeout").value)
        filter_size = self.get_parameter("filter_size").value
        self._reacquire_frames = self.get_parameter("reacquire_frames").value
        self._lost_timeout = self.get_parameter("lost_timeout").value
        self._min_marker_area = float(
            self.get_parameter("min_marker_area_px2").value
        )
        self._max_reprojection_error = float(
            self.get_parameter("max_reprojection_error_px").value
        )
        self._min_pose_quality = float(self.get_parameter("min_pose_quality").value)
        self._frame_id = self.get_parameter("frame_id").value
        start_active = bool(self.get_parameter("start_active").value)
        self._validate_parameters(filter_size)

        self._reference = load_reference(reference_path)
        camera_matrix, distortion = load_calibration(calibration_path)
        self._detector = MarkerDetector(
            self._reference["dictionary"],
            self._reference["marker_length"],
            camera_matrix,
            distortion,
        )
        self._history: deque[dict] = deque(maxlen=filter_size)
        self._last_seen_nanoseconds: int | None = None
        self._consecutive_detections = 0
        self._bridge = CvBridge()
        self._active = start_active
        self._last_image_received = 0.0
        self._last_processed = 0.0
        self._publisher = self.create_publisher(
            DockingArucoError, "/docking/aruco_error", 10
        )
        self._image_subscription = self.create_subscription(
            Image,
            self._image_topic,
            self._image_callback,
            qos_profile_sensor_data,
        )
        self._start_service = self.create_service(
            Trigger, "/docking/tracker/start", self._start_callback
        )
        self.get_logger().info(
            "ArUco docking tracker ready: "
            f"ID={self._reference['marker_id']}, "
            f"filter={filter_size}, reacquire={self._reacquire_frames}, "
            f"image_topic={self._image_topic}"
        )

    def _validate_parameters(self, filter_size: int) -> None:
        if self._fps <= 0.0:
            raise ValueError("fps는 0보다 커야 합니다.")
        if self._image_timeout <= 0.0:
            raise ValueError("image_timeout은 0보다 커야 합니다.")
        if filter_size <= 0 or self._reacquire_frames <= 0:
            raise ValueError("filter_size와 reacquire_frames는 0보다 커야 합니다.")
        if self._lost_timeout <= 0.0:
            raise ValueError("lost_timeout은 0보다 커야 합니다.")
        if self._min_marker_area <= 0.0 or self._max_reprojection_error <= 0.0:
            raise ValueError("마커 면적과 재투영 오차 한계는 0보다 커야 합니다.")
        if not 0.0 <= self._min_pose_quality <= 1.0:
            raise ValueError("min_pose_quality는 0과 1 사이여야 합니다.")

    def _activate_tracker(self) -> None:
        if self._active:
            return
        self._history.clear()
        self._last_seen_nanoseconds = None
        self._consecutive_detections = 0
        self._last_processed = 0.0
        self._active = True
        self.get_logger().info(
            f"Shared image tracking started: {self._image_topic}"
        )

    def _start_callback(self, request, response):
        del request
        if self._active:
            response.success = True
            response.message = "ArUco tracker is already active."
            return response
        image_age = time.monotonic() - self._last_image_received
        if self._last_image_received <= 0.0 or image_age > self._image_timeout:
            response.success = False
            response.message = (
                f"No recent image on {self._image_topic} "
                f"(timeout={self._image_timeout:g}s)."
            )
            return response
        self._activate_tracker()
        response.success = True
        response.message = "Shared camera topic ArUco tracking started."
        return response

    def _image_callback(self, image: Image) -> None:
        now = time.monotonic()
        self._last_image_received = now
        if not self._active:
            return
        if now - self._last_processed < 1.0 / self._fps:
            return
        self._last_processed = now

        stamp = Time.from_msg(image.header.stamp)
        if stamp.nanoseconds <= 0:
            stamp = self.get_clock().now()
        try:
            frame = self._bridge.imgmsg_to_cv2(image, desired_encoding="bgr8")
            expected_size = (
                int(self._reference["height"]),
                int(self._reference["width"]),
            )
            if frame.shape[:2] != expected_size:
                raise ValueError(
                    "카메라 영상 크기가 기준 보정값과 다릅니다: "
                    f"frame={frame.shape[1]}x{frame.shape[0]}, "
                    f"expected={expected_size[1]}x{expected_size[0]}"
                )
            markers = self._detector.detect(frame)
        except Exception as exc:
            self.get_logger().error(
                f"공유 카메라 영상 처리 실패: {exc}",
                throttle_duration_sec=1.0,
            )
            self._publish_invalid(stamp)
            return

        target = next(
            (
                marker
                for marker in markers
                if marker["id"] == self._reference["marker_id"]
            ),
            None,
        )
        if target is None:
            self._handle_missing(stamp)
            return

        if (
            target["area_px2"] < self._min_marker_area
            or target["reprojection_error_px"] > self._max_reprojection_error
            or target["pose_quality"] < self._min_pose_quality
        ):
            self.get_logger().warning(
                "낮은 품질의 ArUco 자세를 제외합니다: "
                f"area={target['area_px2']:.1f}px2, "
                f"reprojection={target['reprojection_error_px']:.2f}px, "
                f"quality={target['pose_quality']:.2f}",
                throttle_duration_sec=1.0,
            )
            self._handle_missing(stamp)
            return

        tvec = target["tvec"]
        center = target["center"]
        self._history.append(
            {
                "tvec": tvec.copy(),
                "rvec": target["rvec"].copy(),
                "center": center.copy(),
                "corners": target["corners"].copy(),
                "area_px2": float(target["area_px2"]),
                "reprojection_error_px": float(
                    target["reprojection_error_px"]
                ),
                "pose_quality": float(target["pose_quality"]),
            }
        )
        self._last_seen_nanoseconds = stamp.nanoseconds
        self._consecutive_detections += 1
        if self._consecutive_detections < self._reacquire_frames:
            self._publish_invalid(stamp)
            return

        measurement = filtered_pose_measurement(self._history, self._reference)
        message = DockingArucoError()
        message.header.stamp = stamp.to_msg()
        message.header.frame_id = self._frame_id
        message.detected = True
        message.goal_pose_valid = True
        message.goal_x = measurement["goal_x"]
        message.goal_y = measurement["goal_y"]
        message.goal_yaw_rad = measurement["goal_yaw_rad"]
        message.marker_tvec_x = float(measurement["marker_tvec"][0])
        message.marker_tvec_y = float(measurement["marker_tvec"][1])
        message.marker_tvec_z = float(measurement["marker_tvec"][2])
        message.marker_rvec_x = float(measurement["marker_rvec"][0])
        message.marker_rvec_y = float(measurement["marker_rvec"][1])
        message.marker_rvec_z = float(measurement["marker_rvec"][2])
        message.marker_center_x_px = float(measurement["marker_center"][0])
        message.marker_center_y_px = float(measurement["marker_center"][1])
        message.marker_corners_px = [
            float(value) for value in measurement["marker_corners"]
        ]
        message.marker_area_px2 = measurement["marker_area_px2"]
        message.reprojection_error_px = measurement["reprojection_error_px"]
        message.pose_quality = measurement["pose_quality"]
        message.marker_bearing_rad = measurement["marker_bearing_rad"]
        message.marker_base_x = measurement["marker_base_x"]
        message.marker_base_y = measurement["marker_base_y"]
        message.error_x = measurement["error_x"]
        message.error_z = measurement["error_z"]
        message.error_yaw_deg = measurement["error_yaw_deg"]
        message.center_error_x_px = measurement["center_error_x_px"]
        self._publisher.publish(message)

    def _handle_missing(self, stamp) -> None:
        self._consecutive_detections = 0
        # Invalidate visual data on the first missing frame. The controller may
        # use its separately bounded, low-speed odometry hold; it never reuses
        # the last camera-relative velocity command.
        self._publish_invalid(stamp)
        if self._last_seen_nanoseconds is None:
            self._history.clear()
            return
        elapsed = (stamp.nanoseconds - self._last_seen_nanoseconds) / 1e9
        if elapsed >= self._lost_timeout:
            self._history.clear()

    def _publish_invalid(self, stamp) -> None:
        message = DockingArucoError()
        message.header.stamp = stamp.to_msg()
        message.header.frame_id = self._frame_id
        message.detected = False
        message.goal_pose_valid = False
        self._publisher.publish(message)

    def destroy_node(self):
        self._active = False
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = ArucoTrackerNode()
        rclpy.spin(node)
    except (RuntimeError, ValueError) as exc:
        if node is not None:
            node.get_logger().fatal(str(exc))
        else:
            print(f"ArUco tracker 시작 실패: {exc}")
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

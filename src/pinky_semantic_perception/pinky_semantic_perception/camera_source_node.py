"""Publish the Pinky camera as standard ROS Image and CameraInfo topics."""

from __future__ import annotations

import math

from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image


class PinkyCameraSource(Node):
    """Small adapter around ``pinkylib.Camera`` for the physical robot."""

    def __init__(self) -> None:
        """Initialize the physical camera adapter."""
        super().__init__('pinky_camera_source')
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera_info')
        self.declare_parameter('frame_id', 'front_camera_link')
        self.declare_parameter('publish_rate', 10.0)
        self.declare_parameter('horizontal_fov_deg', 66.0)
        self.declare_parameter('rotate_180', False)
        self.declare_parameter('encoding', 'bgr8')

        try:
            import cv2
            import numpy as np
            from pinkylib import Camera
        except ImportError as exc:
            raise RuntimeError(
                'camera_source requires cv2, numpy and pinkylib on the robot'
            ) from exc

        self._cv2 = cv2
        self._np = np
        self._bridge = CvBridge()
        self._camera = Camera()
        self._camera.start()

        image_topic = str(self.get_parameter('image_topic').value)
        info_topic = str(self.get_parameter('camera_info_topic').value)
        self._image_pub = self.create_publisher(
            Image,
            image_topic,
            qos_profile_sensor_data,
        )
        info_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._info_pub = self.create_publisher(
            CameraInfo, info_topic, info_qos
        )

        rate = float(self.get_parameter('publish_rate').value)
        if rate <= 0.0:
            raise ValueError('publish_rate must be positive')
        self._timer = self.create_timer(1.0 / rate, self._publish_frame)
        self._error_count = 0
        self.get_logger().info(
            f'Pinky camera source started: {image_topic}, {rate:.1f} Hz'
        )

    def _publish_frame(self) -> None:
        try:
            frame = self._np.asarray(self._camera.get_frame())
            if frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(
                    f'unexpected camera frame shape: {frame.shape}'
                )
            if bool(self.get_parameter('rotate_180').value):
                frame = self._cv2.rotate(frame, self._cv2.ROTATE_180)
            stamp = self.get_clock().now().to_msg()
            frame_id = str(self.get_parameter('frame_id').value)
            encoding = str(self.get_parameter('encoding').value)
            image = self._bridge.cv2_to_imgmsg(frame, encoding=encoding)
            image.header.stamp = stamp
            image.header.frame_id = frame_id
            self._image_pub.publish(image)
            self._info_pub.publish(
                self._camera_info(
                    frame.shape[1], frame.shape[0], stamp, frame_id
                )
            )
            self._error_count = 0
        except Exception as exc:  # noqa: B902 - camera I/O must not kill node
            self._error_count += 1
            if self._error_count == 1 or self._error_count % 25 == 0:
                self.get_logger().error(
                    f'camera capture failed ({self._error_count}): {exc}'
                )

    def _camera_info(self, width: int, height: int, stamp, frame_id: str):
        horizontal_fov = math.radians(
            float(self.get_parameter('horizontal_fov_deg').value)
        )
        focal = width / (2.0 * math.tan(horizontal_fov / 2.0))
        center_x = (width - 1.0) / 2.0
        center_y = (height - 1.0) / 2.0
        info = CameraInfo()
        info.header.stamp = stamp
        info.header.frame_id = frame_id
        info.width = width
        info.height = height
        info.distortion_model = 'plumb_bob'
        info.d = [0.0] * 5
        info.k = [
            focal, 0.0, center_x,
            0.0, focal, center_y,
            0.0, 0.0, 1.0,
        ]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [
            focal, 0.0, center_x, 0.0,
            0.0, focal, center_y, 0.0,
            0.0, 0.0, 1.0, 0.0,
        ]
        return info

    def destroy_node(self):
        """Close the camera before destroying the ROS node."""
        try:
            self._camera.close()
        finally:
            return super().destroy_node()


def main(args=None) -> None:
    """Run the camera source node."""
    rclpy.init(args=args)
    node = PinkyCameraSource()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

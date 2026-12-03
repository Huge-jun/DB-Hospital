"""Fuse YOLO detections with lidar and the active Nav2 path."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
import time

from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Path
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Bool, Header, String
import tf2_geometry_msgs  # noqa: F401 - registers PointStamped transforms
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2DArray
from visualization_msgs.msg import Marker, MarkerArray

from .geometry import ConsecutiveEvidence
from .geometry import focal_length_from_fov
from .geometry import nearest_cluster
from .geometry import normalize_angle
from .geometry import obstacle_ring
from .geometry import pixel_to_bearing
from .geometry import point_is_on_path
from .geometry import PresenceLatch
from .geometry import ranges_in_sector
from .geometry import ray_fan
from .geometry import scan_has_path_obstacle


@dataclass(frozen=True)
class SemanticObject:
    """A fused object in the configured global frame."""

    class_name: str
    confidence: float
    x: float
    y: float
    source_x: float
    source_y: float
    source_frame: str
    distance: float
    bearing: float
    on_path: bool


class SemanticFusion(Node):
    """Project camera detections onto lidar points and the Nav2 plan."""

    def __init__(self) -> None:
        """Create fusion subscriptions, state, and debug publishers."""
        super().__init__('pinky_semantic_fusion')
        self._declare_parameters()
        self._validate_gate_parameters()

        self._scans: deque[tuple[float, LaserScan]] = deque()
        self._last_scan_received = 0.0
        self._last_detection_received = 0.0
        self._last_path_received = 0.0
        self._camera_info: CameraInfo | None = None
        self._path: Path | None = None
        self._cache: dict[str, tuple[float, list[SemanticObject]]] = {}
        self._cloud_frame = str(
            self.get_parameter('scan_frame_fallback').value
        )
        self._camera_to_scan_yaw_current = float(
            self.get_parameter('camera_to_scan_yaw_fallback').value
        )
        self._person_path_latch = PresenceLatch(
            clear_after=float(self.get_parameter('person_clear_seconds').value)
        )
        self._chair_path_latch = PresenceLatch(
            clear_after=float(
                self.get_parameter('obstacle_hold_seconds').value
            )
        )
        self._chair_evidence = ConsecutiveEvidence(
            required=int(self.get_parameter('chair_consecutive_frames').value)
        )
        self._inference_gate_latch = PresenceLatch(
            clear_after=float(
                self.get_parameter('inference_gate_hold_seconds').value
            )
        )

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(
            self._tf_buffer, self, spin_thread=False
        )

        self._obstacle_pub = self.create_publisher(
            PointCloud2,
            str(self.get_parameter('obstacles_topic').value),
            qos_profile_sensor_data,
        )
        self._people_pub = self.create_publisher(
            PointCloud2,
            str(self.get_parameter('people_topic').value),
            qos_profile_sensor_data,
        )
        self._clearing_pub = self.create_publisher(
            PointCloud2,
            str(self.get_parameter('clearing_topic').value),
            qos_profile_sensor_data,
        )
        self._person_on_path_pub = self.create_publisher(
            Bool, str(self.get_parameter('person_on_path_topic').value), 10
        )
        self._chair_on_path_pub = self.create_publisher(
            Bool, str(self.get_parameter('chair_on_path_topic').value), 10
        )
        self._health_pub = self.create_publisher(
            Bool, str(self.get_parameter('health_topic').value), 10
        )
        self._inference_gate_pub = self.create_publisher(
            Bool,
            str(self.get_parameter('inference_gate_topic').value),
            10,
        )
        self._marker_pub = self.create_publisher(
            MarkerArray, str(self.get_parameter('markers_topic').value), 10
        )
        self._debug_pub = self.create_publisher(
            String, str(self.get_parameter('debug_topic').value), 10
        )

        self.create_subscription(
            Detection2DArray,
            str(self.get_parameter('detections_topic').value),
            self._on_detections,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            LaserScan,
            str(self.get_parameter('scan_topic').value),
            self._on_scan,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            CameraInfo,
            str(self.get_parameter('camera_info_topic').value),
            self._on_camera_info,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Path,
            str(self.get_parameter('path_topic').value),
            self._on_path,
            10,
        )
        self._publish_timer = self.create_timer(0.10, self._publish_outputs)
        self.get_logger().info(
            'Semantic fusion started: Detection2D + LaserScan + Nav2 Path'
        )

    def _declare_parameters(self) -> None:
        self.declare_parameter(
            'detections_topic', '/semantic_perception/detections'
        )
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('camera_info_topic', '/camera/camera_info')
        self.declare_parameter('path_topic', '/plan')
        self.declare_parameter(
            'obstacles_topic', '/semantic_perception/obstacles'
        )
        self.declare_parameter('people_topic', '/semantic_perception/people')
        self.declare_parameter(
            'clearing_topic', '/semantic_perception/clearing'
        )
        self.declare_parameter(
            'person_on_path_topic', '/semantic_perception/person_on_path'
        )
        self.declare_parameter(
            'chair_on_path_topic', '/semantic_perception/chair_on_path'
        )
        self.declare_parameter(
            'health_topic', '/semantic_perception/fusion_healthy'
        )
        self.declare_parameter(
            'inference_gate_topic',
            '/semantic_perception/inference_requested',
        )
        self.declare_parameter('markers_topic', '/semantic_perception/markers')
        self.declare_parameter(
            'debug_topic', '/semantic_perception/fusion_debug'
        )
        self.declare_parameter('global_frame', 'map')
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('camera_frame', 'front_camera_link')
        self.declare_parameter('scan_frame_fallback', 'rplidar_link')
        self.declare_parameter('image_width', 640)
        self.declare_parameter('horizontal_fov_deg', 66.0)
        self.declare_parameter('camera_to_scan_yaw_fallback', math.pi)
        self.declare_parameter('max_scan_age_seconds', 0.30)
        self.declare_parameter('scan_history_seconds', 5.0)
        self.declare_parameter('scan_timeout_seconds', 1.0)
        self.declare_parameter('detection_timeout_seconds', 5.0)
        self.declare_parameter('inference_gate_path_timeout_seconds', 5.0)
        self.declare_parameter('inference_gate_corridor', 0.35)
        self.declare_parameter('inference_gate_lookahead_distance', 1.50)
        self.declare_parameter('inference_gate_hold_seconds', 3.0)
        self.declare_parameter('inference_gate_scan_stride', 1)
        self.declare_parameter('max_fusion_range', 2.50)
        self.declare_parameter('person_obstacle_radius', 0.35)
        self.declare_parameter('chair_obstacle_radius', 0.20)
        self.declare_parameter('person_path_corridor', 0.35)
        self.declare_parameter('chair_path_corridor', 0.25)
        self.declare_parameter('path_lookahead_distance', 1.50)
        self.declare_parameter('person_clear_seconds', 3.0)
        self.declare_parameter('chair_consecutive_frames', 2)
        self.declare_parameter('obstacle_hold_seconds', 0.60)
        self.declare_parameter('ring_sample_count', 16)
        self.declare_parameter('clearing_ray_count', 17)

    def _validate_gate_parameters(self) -> None:
        positive_parameters = (
            'inference_gate_path_timeout_seconds',
            'inference_gate_corridor',
            'inference_gate_lookahead_distance',
            'inference_gate_hold_seconds',
        )
        if any(
            float(self.get_parameter(name).value) <= 0.0
            for name in positive_parameters
        ):
            raise ValueError('inference gate distances and timeouts must be positive')
        if int(self.get_parameter('inference_gate_scan_stride').value) <= 0:
            raise ValueError('inference_gate_scan_stride must be positive')

    def _on_scan(self, scan: LaserScan) -> None:
        received_at = time.monotonic()
        self._last_scan_received = received_at
        self._scans.append((received_at, scan))
        history = float(self.get_parameter('scan_history_seconds').value)
        while self._scans and received_at - self._scans[0][0] > history:
            self._scans.popleft()

    def _on_camera_info(self, info: CameraInfo) -> None:
        self._camera_info = info

    def _on_path(self, path: Path) -> None:
        self._path = path
        self._last_path_received = time.monotonic()

    def _on_detections(self, message: Detection2DArray) -> None:
        self._last_detection_received = time.monotonic()
        scan = self._select_scan(message)
        now = time.monotonic()
        if scan is None:
            self._chair_evidence.update(False)
            self._update_path_latches([], now)
            return

        fused: list[SemanticObject] = []
        for detection in message.detections:
            semantic_object = self._fuse_detection(message, detection, scan)
            if semantic_object is not None:
                fused.append(semantic_object)

        people = [item for item in fused if item.class_name == 'person']
        chairs = [item for item in fused if item.class_name == 'chair']
        if people:
            self._cache['person'] = (now, people)
        chair_confirmed = self._chair_evidence.update(bool(chairs))
        if chairs and chair_confirmed:
            self._cache['chair'] = (now, chairs)
        self._update_path_latches(
            people + (chairs if chair_confirmed else []), now
        )

    def _select_scan(self, detections: Detection2DArray) -> LaserScan | None:
        """
        Return the lidar scan captured closest to the camera frame.

        Inference can take longer than the allowed sensor skew on a Raspberry
        Pi, so comparing only with the newest scan would reject valid frames.
        """
        if not self._scans:
            return None
        detection_ns = Time.from_msg(detections.header.stamp).nanoseconds
        if detection_ns == 0:
            return self._scans[-1][1]
        scan = min(
            (item[1] for item in self._scans),
            key=lambda item: abs(
                Time.from_msg(item.header.stamp).nanoseconds - detection_ns
            ),
        )
        if not self._timestamps_are_close(detections, scan):
            return None
        return scan

    def _timestamps_are_close(
        self, detections: Detection2DArray, scan: LaserScan
    ) -> bool:
        detection_ns = Time.from_msg(detections.header.stamp).nanoseconds
        scan_ns = Time.from_msg(scan.header.stamp).nanoseconds
        if detection_ns == 0 or scan_ns == 0:
            return True
        age = abs(detection_ns - scan_ns) / 1_000_000_000.0
        return age <= float(self.get_parameter('max_scan_age_seconds').value)

    def _fuse_detection(self, array_message, detection, scan):
        if not detection.results:
            return None
        hypothesis = detection.results[0].hypothesis
        class_name = str(hypothesis.class_id)
        if class_name not in ('person', 'chair'):
            return None

        focal_x, center_x = self._camera_intrinsics()
        half_width = float(detection.bbox.size_x) / 2.0
        box_center = float(detection.bbox.center.position.x)
        camera_left = pixel_to_bearing(
            box_center - half_width, focal_x, center_x
        )
        camera_right = pixel_to_bearing(
            box_center + half_width, focal_x, center_x
        )
        camera_frame = array_message.header.frame_id or str(
            self.get_parameter('camera_frame').value
        )
        camera_to_scan_yaw = self._camera_to_scan_yaw(
            camera_frame, scan.header.frame_id
        )
        self._camera_to_scan_yaw_current = camera_to_scan_yaw
        sector_start = normalize_angle(camera_left + camera_to_scan_yaw)
        sector_end = normalize_angle(camera_right + camera_to_scan_yaw)
        maximum_range = min(
            float(scan.range_max),
            float(self.get_parameter('max_fusion_range').value),
        )
        samples = ranges_in_sector(
            scan.ranges,
            float(scan.angle_min),
            float(scan.angle_increment),
            sector_start,
            sector_end,
            max(float(scan.range_min), 0.02),
            maximum_range,
        )
        match = nearest_cluster(samples)
        if match is None:
            return None
        bearing, distance = match
        self._cloud_frame = scan.header.frame_id or str(
            self.get_parameter('scan_frame_fallback').value
        )
        scan_x = distance * math.cos(bearing)
        scan_y = distance * math.sin(bearing)
        global_point = self._transform_point(
            scan_x,
            scan_y,
            scan.header.frame_id,
            str(self.get_parameter('global_frame').value),
            scan.header.stamp,
        )
        if global_point is None:
            return None
        on_path = point_is_on_path(
            (global_point.point.x, global_point.point.y),
            self._path_points(global_point.header.frame_id),
            self._path_corridor(class_name),
            float(self.get_parameter('path_lookahead_distance').value),
        )
        return SemanticObject(
            class_name=class_name,
            confidence=float(hypothesis.score),
            x=float(global_point.point.x),
            y=float(global_point.point.y),
            source_x=scan_x,
            source_y=scan_y,
            source_frame=self._cloud_frame,
            distance=distance,
            bearing=bearing,
            on_path=on_path,
        )

    def _camera_intrinsics(self) -> tuple[float, float]:
        info = self._camera_info
        if info is not None and info.width > 0 and info.k[0] > 0.0:
            return float(info.k[0]), float(info.k[2])
        image_width = int(self.get_parameter('image_width').value)
        horizontal_fov = math.radians(
            float(self.get_parameter('horizontal_fov_deg').value)
        )
        return (
            focal_length_from_fov(image_width, horizontal_fov),
            (image_width - 1.0) / 2.0,
        )

    def _camera_to_scan_yaw(
        self, camera_frame: str, scan_frame: str
    ) -> float:
        try:
            transform = self._tf_buffer.lookup_transform(
                scan_frame,
                camera_frame,
                Time(),
                timeout=Duration(seconds=0.05),
            )
            rotation = transform.transform.rotation
            return math.atan2(
                2.0 * (rotation.w * rotation.z + rotation.x * rotation.y),
                1.0
                - 2.0 * (
                    rotation.y * rotation.y + rotation.z * rotation.z
                ),
            )
        except TransformException:
            return float(
                self.get_parameter('camera_to_scan_yaw_fallback').value
            )

    def _transform_point(
        self,
        x: float,
        y: float,
        source_frame: str,
        target_frame: str,
        stamp,
    ) -> PointStamped | None:
        point = PointStamped()
        point.header.frame_id = source_frame
        point.header.stamp = stamp
        point.point.x = x
        point.point.y = y
        try:
            return self._tf_buffer.transform(
                point, target_frame, timeout=Duration(seconds=0.10)
            )
        except TransformException as exc:
            self.get_logger().warning(
                f'cannot transform semantic obstacle {source_frame} -> '
                f'{target_frame}: {exc}',
                throttle_duration_sec=5.0,
            )
            return None

    def _path_points(self, expected_frame: str):
        path = self._path
        if path is None or path.header.frame_id != expected_frame:
            return []
        points = [
            (float(pose.pose.position.x), float(pose.pose.position.y))
            for pose in path.poses
        ]
        if len(points) < 2:
            return points
        try:
            transform = self._tf_buffer.lookup_transform(
                expected_frame,
                str(self.get_parameter('base_frame').value),
                Time(),
                timeout=Duration(seconds=0.05),
            )
            robot_x = float(transform.transform.translation.x)
            robot_y = float(transform.transform.translation.y)
            nearest = min(
                range(len(points)),
                key=lambda index: math.dist(
                    points[index], (robot_x, robot_y)
                ),
            )
            return points[min(nearest, len(points) - 2):]
        except TransformException:
            return points

    def _path_corridor(self, class_name: str) -> float:
        parameter = (
            'person_path_corridor'
            if class_name == 'person'
            else 'chair_path_corridor'
        )
        return float(self.get_parameter(parameter).value)

    def _obstacle_radius(self, class_name: str) -> float:
        parameter = (
            'person_obstacle_radius'
            if class_name == 'person'
            else 'chair_obstacle_radius'
        )
        return float(self.get_parameter(parameter).value)

    def _update_path_latches(
        self, objects: list[SemanticObject], now: float
    ) -> None:
        self._person_path_latch.update(
            any(
                item.class_name == 'person' and item.on_path
                for item in objects
            ),
            now,
        )
        self._chair_path_latch.update(
            any(
                item.class_name == 'chair' and item.on_path
                for item in objects
            ),
            now,
        )

    def _active_objects(self, now: float) -> list[SemanticObject]:
        hold_seconds = float(self.get_parameter('obstacle_hold_seconds').value)
        active = []
        expired = []
        for class_name, (seen_at, objects) in self._cache.items():
            if now - seen_at <= hold_seconds:
                active.extend(objects)
            else:
                expired.append(class_name)
        for class_name in expired:
            del self._cache[class_name]
        return active

    def _inference_gate_state(self, now: float) -> tuple[bool, str]:
        path_timeout = float(
            self.get_parameter('inference_gate_path_timeout_seconds').value
        )
        if (
            self._path is None
            or len(self._path.poses) < 2
            or now - self._last_path_received > path_timeout
        ):
            return self._inference_gate_latch.update(False, now), 'no_active_path'

        scan_timeout = float(
            self.get_parameter('scan_timeout_seconds').value
        )
        if (
            not self._scans
            or now - self._last_scan_received > scan_timeout
        ):
            self._inference_gate_latch.update(True, now)
            return True, 'scan_unavailable'

        candidate = self._scan_has_path_obstacle(self._scans[-1][1])
        if candidate is None:
            self._inference_gate_latch.update(True, now)
            return True, 'transform_unavailable'
        active = self._inference_gate_latch.update(candidate, now)
        if candidate:
            return active, 'path_obstacle'
        if active:
            return active, 'clear_hold'
        return False, 'path_clear'

    def _scan_has_path_obstacle(self, scan: LaserScan) -> bool | None:
        path = self._path
        if path is None:
            return False
        path_frame = path.header.frame_id or str(
            self.get_parameter('global_frame').value
        )
        scan_frame = scan.header.frame_id or str(
            self.get_parameter('scan_frame_fallback').value
        )
        try:
            transform = self._tf_buffer.lookup_transform(
                path_frame,
                scan_frame,
                Time(),
                timeout=Duration(seconds=0.05),
            )
        except TransformException as exc:
            self.get_logger().warning(
                f'cannot evaluate inference gate {scan_frame} -> '
                f'{path_frame}: {exc}',
                throttle_duration_sec=5.0,
            )
            return None

        rotation = transform.transform.rotation
        yaw = math.atan2(
            2.0 * (rotation.w * rotation.z + rotation.x * rotation.y),
            1.0
            - 2.0 * (
                rotation.y * rotation.y + rotation.z * rotation.z
            ),
        )
        translation = transform.transform.translation
        maximum_range = min(
            float(scan.range_max),
            float(self.get_parameter('max_fusion_range').value),
        )
        return scan_has_path_obstacle(
            scan.ranges,
            float(scan.angle_min),
            float(scan.angle_increment),
            max(float(scan.range_min), 0.02),
            maximum_range,
            float(translation.x),
            float(translation.y),
            yaw,
            self._path_points(path_frame),
            float(self.get_parameter('inference_gate_corridor').value),
            float(
                self.get_parameter(
                    'inference_gate_lookahead_distance'
                ).value
            ),
            int(self.get_parameter('inference_gate_scan_stride').value),
        )

    def _publish_outputs(self) -> None:
        now = time.monotonic()
        objects = self._active_objects(now)
        inference_requested, gate_reason = self._inference_gate_state(now)
        # Clear timers are based on the last actual fused detection, not on
        # the short point-cloud cache used to smooth costmap observations.
        self._update_path_latches([], now)
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self._cloud_frame
        sample_count = int(self.get_parameter('ring_sample_count').value)
        all_points = []
        people_points = []
        for item in objects:
            points = obstacle_ring(
                item.source_x,
                item.source_y,
                self._obstacle_radius(item.class_name),
                sample_count,
            )
            all_points.extend(points)
            if item.class_name == 'person' and item.on_path:
                people_points.extend(points)
        self._obstacle_pub.publish(
            point_cloud2.create_cloud_xyz32(header, all_points)
        )
        self._people_pub.publish(
            point_cloud2.create_cloud_xyz32(header, people_points)
        )
        self._clearing_pub.publish(
            point_cloud2.create_cloud_xyz32(
                header,
                self._clearing_points(),
            )
        )
        self._person_on_path_pub.publish(
            Bool(data=self._person_path_latch.active)
        )
        self._chair_on_path_pub.publish(
            Bool(data=self._chair_path_latch.active)
        )
        self._health_pub.publish(Bool(data=self._is_healthy(now)))
        self._inference_gate_pub.publish(Bool(data=inference_requested))
        self._marker_pub.publish(self._markers(objects))
        debug = String()
        debug.data = json.dumps(
            {
                'healthy': self._is_healthy(now),
                'inference_requested': inference_requested,
                'inference_gate_reason': gate_reason,
                'person_on_path': self._person_path_latch.active,
                'chair_on_path': self._chair_path_latch.active,
                'objects': [
                    {
                        'class': item.class_name,
                        'confidence': round(item.confidence, 3),
                        'x': round(item.x, 3),
                        'y': round(item.y, 3),
                        'range': round(item.distance, 3),
                        'bearing_deg': round(math.degrees(item.bearing), 1),
                        'on_path': item.on_path,
                    }
                    for item in objects
                ],
            },
            ensure_ascii=False,
        )
        self._debug_pub.publish(debug)

    def _is_healthy(self, now: float) -> bool:
        scan_timeout = float(
            self.get_parameter('scan_timeout_seconds').value
        )
        detection_timeout = float(
            self.get_parameter('detection_timeout_seconds').value
        )
        return (
            now - self._last_scan_received <= scan_timeout
            and now - self._last_detection_received <= detection_timeout
        )

    def _clearing_points(self) -> list[tuple[float, float, float]]:
        half_fov = math.radians(
            float(self.get_parameter('horizontal_fov_deg').value)
        ) / 2.0
        yaw = self._camera_to_scan_yaw_current
        return ray_fan(
            yaw - half_fov,
            yaw + half_fov,
            float(self.get_parameter('max_fusion_range').value),
            int(self.get_parameter('clearing_ray_count').value),
        )

    def _markers(self, objects: list[SemanticObject]) -> MarkerArray:
        array = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        array.markers.append(clear)
        marker_header = Header()
        marker_header.stamp = self.get_clock().now().to_msg()
        marker_header.frame_id = str(
            self.get_parameter('global_frame').value
        )
        for index, item in enumerate(objects):
            marker = Marker()
            marker.header = marker_header
            marker.ns = 'semantic_obstacles'
            marker.id = index
            marker.type = Marker.CYLINDER
            marker.action = Marker.ADD
            marker.pose.position.x = item.x
            marker.pose.position.y = item.y
            marker.pose.position.z = 0.05
            marker.pose.orientation.w = 1.0
            diameter = 2.0 * self._obstacle_radius(item.class_name)
            marker.scale.x = diameter
            marker.scale.y = diameter
            marker.scale.z = 0.10
            if item.class_name == 'person':
                marker.color.r = 1.0
                marker.color.g = 0.2
            else:
                marker.color.r = 0.9
                marker.color.g = 0.7
            marker.color.b = 0.1
            marker.color.a = 0.55 if item.on_path else 0.30
            marker.lifetime.nanosec = 300_000_000
            array.markers.append(marker)
        return array


def main(args=None) -> None:
    """Run the semantic fusion node."""
    rclpy.init(args=args)
    node = SemanticFusion()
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

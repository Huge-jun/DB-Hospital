"""YOLOv8n person and chair detector publishing standard vision messages."""

from __future__ import annotations

import json
import os
import time

from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from vision_msgs.msg import Detection2DArray

from .detection_conversion import COCO_CHAIR, COCO_PERSON
from .detection_conversion import yolo_results_to_detections


class YoloDetector(Node):
    """Run the verified YOLOv8n model on incoming ROS images."""

    def __init__(self) -> None:
        """Load YOLOv8n and create the ROS interfaces."""
        super().__init__('pinky_yolo_detector')
        self.declare_parameter('model', '~/yolov8n.pt')
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter(
            'detections_topic', '/semantic_perception/detections'
        )
        self.declare_parameter(
            'status_topic', '/semantic_perception/detector_status'
        )
        self.declare_parameter('person_min_confidence', 0.35)
        self.declare_parameter('chair_min_confidence', 0.30)
        self.declare_parameter('image_size', 320)
        self.declare_parameter('inference_period', 0.20)
        self.declare_parameter(
            'inference_gate_topic',
            '/semantic_perception/inference_requested',
        )
        self.declare_parameter('inference_gate_timeout_seconds', 1.0)
        self.declare_parameter('torch_threads', 2)
        self.declare_parameter('device', 'cpu')

        try:
            import torch
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                'yolo_detector requires the verified ultralytics and torch '
                'installation on the robot'
            ) from exc

        threads = int(self.get_parameter('torch_threads').value)
        torch.set_num_threads(max(1, threads))
        model_path = os.path.expanduser(
            str(self.get_parameter('model').value)
        )
        if not os.path.isfile(model_path):
            raise RuntimeError(
                f'YOLO model does not exist: {model_path}. '
                'Pass model:=/absolute/path/to/yolov8n.pt.'
            )
        self._model = YOLO(model_path)
        self._bridge = CvBridge()
        self._last_inference = 0.0
        self._error_count = 0
        self._inference_requested = True
        self._last_gate_received = 0.0

        detections_topic = str(self.get_parameter('detections_topic').value)
        self._detections_pub = self.create_publisher(
            Detection2DArray, detections_topic, qos_profile_sensor_data
        )
        self._status_pub = self.create_publisher(
            String, str(self.get_parameter('status_topic').value), 10
        )
        latest_image_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.create_subscription(
            Image,
            str(self.get_parameter('image_topic').value),
            self._on_image,
            latest_image_qos,
        )
        self.create_subscription(
            Bool,
            str(self.get_parameter('inference_gate_topic').value),
            self._on_inference_gate,
            10,
        )
        if float(
            self.get_parameter('inference_gate_timeout_seconds').value
        ) <= 0.0:
            raise ValueError('inference_gate_timeout_seconds must be positive')
        self.get_logger().info(
            f'YOLO detector started: model={model_path}, '
            f'output={detections_topic}'
        )

    def _on_inference_gate(self, message: Bool) -> None:
        self._inference_requested = bool(message.data)
        self._last_gate_received = time.monotonic()

    def _inference_mode(self, now: float) -> tuple[bool, str]:
        timeout = float(
            self.get_parameter('inference_gate_timeout_seconds').value
        )
        if self._last_gate_received <= 0.0:
            return True, 'gate_not_received'
        if now - self._last_gate_received > timeout:
            return True, 'gate_stale'
        if self._inference_requested:
            return True, 'path_obstacle'
        return False, 'path_clear'

    def _on_image(self, image_msg: Image) -> None:
        now = time.monotonic()
        period = float(self.get_parameter('inference_period').value)
        if now - self._last_inference < period:
            return
        self._last_inference = now

        output = Detection2DArray()
        output.header = image_msg.header
        inference_active, mode = self._inference_mode(now)
        if not inference_active:
            self._detections_pub.publish(output)
            self._publish_status(
                ok=True,
                count=0,
                latency=0.0,
                error='',
                inference_active=False,
                mode=mode,
            )
            self._error_count = 0
            return

        started = time.monotonic()
        try:
            frame = self._bridge.imgmsg_to_cv2(
                image_msg, desired_encoding='bgr8'
            )
            minimum_confidence = min(
                float(self.get_parameter('person_min_confidence').value),
                float(self.get_parameter('chair_min_confidence').value),
            )
            results = self._model(
                frame,
                classes=[COCO_PERSON, COCO_CHAIR],
                conf=minimum_confidence,
                imgsz=int(self.get_parameter('image_size').value),
                device=str(self.get_parameter('device').value),
                verbose=False,
            )
            output.detections = yolo_results_to_detections(
                results,
                image_msg.header,
                {
                    COCO_PERSON: float(
                        self.get_parameter('person_min_confidence').value
                    ),
                    COCO_CHAIR: float(
                        self.get_parameter('chair_min_confidence').value
                    ),
                },
            )
            self._detections_pub.publish(output)
            self._publish_status(
                ok=True,
                count=len(output.detections),
                latency=time.monotonic() - started,
                error='',
                inference_active=True,
                mode=mode,
            )
            self._error_count = 0
        except Exception as exc:  # noqa: B902 - publish model failure status
            self._error_count += 1
            self._publish_status(
                ok=False,
                count=0,
                latency=time.monotonic() - started,
                error=str(exc),
                inference_active=True,
                mode=mode,
            )
            if self._error_count == 1 or self._error_count % 25 == 0:
                self.get_logger().error(
                    f'YOLO inference failed ({self._error_count}): {exc}'
                )

    def _publish_status(
        self,
        *,
        ok: bool,
        count: int,
        latency: float,
        error: str,
        inference_active: bool,
        mode: str,
    ) -> None:
        message = String()
        message.data = json.dumps(
            {
                'ok': ok,
                'detection_count': count,
                'inference_ms': round(latency * 1000.0, 1),
                'error': error,
                'inference_active': inference_active,
                'mode': mode,
            },
            ensure_ascii=False,
        )
        self._status_pub.publish(message)


def main(args=None) -> None:
    """Run the YOLO detector node."""
    rclpy.init(args=args)
    node = YoloDetector()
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

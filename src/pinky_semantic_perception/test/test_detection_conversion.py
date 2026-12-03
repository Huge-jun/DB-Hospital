"""Tests for the YOLO-to-ROS detection contract."""

from pinky_semantic_perception.detection_conversion import COCO_CHAIR
from pinky_semantic_perception.detection_conversion import COCO_PERSON
from pinky_semantic_perception.detection_conversion import (
    yolo_results_to_detections,
)

from std_msgs.msg import Header


class FakeCoordinates:
    """Minimal tensor-like coordinate row used by the converter."""

    def __init__(self, values):
        """Store values returned by ``tolist``."""
        self._values = values

    def tolist(self):
        """Return coordinates like an Ultralytics tensor row."""
        return self._values


class FakeBox:
    """Minimal Ultralytics box contract."""

    def __init__(self, class_id, confidence, coordinates):
        """Build tensor-like class, confidence, and xyxy fields."""
        self.cls = [class_id]
        self.conf = [confidence]
        self.xyxy = [FakeCoordinates(coordinates)]


class FakeResult:
    """Minimal Ultralytics result contract."""

    def __init__(self, boxes):
        """Store result boxes."""
        self.boxes = boxes


def test_supported_boxes_become_standard_detection_messages():
    """Person and chair boxes keep class, score, center, and dimensions."""
    results = [
        FakeResult(
            [
                FakeBox(COCO_PERSON, 0.90, [10.0, 20.0, 50.0, 100.0]),
                FakeBox(COCO_CHAIR, 0.80, [100.0, 40.0, 180.0, 120.0]),
            ]
        )
    ]

    detections = yolo_results_to_detections(
        results,
        Header(frame_id='front_camera_link'),
        {COCO_PERSON: 0.35, COCO_CHAIR: 0.60},
    )

    assert [item.results[0].hypothesis.class_id for item in detections] == [
        'person',
        'chair',
    ]
    assert detections[0].bbox.center.position.x == 30.0
    assert detections[0].bbox.center.position.y == 60.0
    assert detections[0].bbox.size_x == 40.0
    assert detections[0].bbox.size_y == 80.0


def test_low_confidence_and_unrelated_classes_are_removed():
    """Only configured classes above their own thresholds are published."""
    results = [
        FakeResult(
            [
                FakeBox(COCO_PERSON, 0.20, [0.0, 0.0, 10.0, 10.0]),
                FakeBox(COCO_CHAIR, 0.59, [0.0, 0.0, 10.0, 10.0]),
                FakeBox(2, 0.99, [0.0, 0.0, 10.0, 10.0]),
            ]
        )
    ]

    detections = yolo_results_to_detections(
        results,
        Header(),
        {COCO_PERSON: 0.35, COCO_CHAIR: 0.60},
    )

    assert detections == []

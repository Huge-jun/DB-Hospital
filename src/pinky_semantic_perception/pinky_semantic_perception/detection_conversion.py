"""Convert Ultralytics-style result boxes to standard ROS detections."""

from __future__ import annotations

from vision_msgs.msg import Detection2D, ObjectHypothesisWithPose


COCO_PERSON = 0
COCO_CHAIR = 56
CLASS_NAMES = {COCO_PERSON: 'person', COCO_CHAIR: 'chair'}


def yolo_results_to_detections(results, header, thresholds):
    """Convert supported YOLO boxes, applying per-class confidence limits."""
    detections = []
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            if class_id not in CLASS_NAMES:
                continue
            if confidence < thresholds[class_id]:
                continue
            x1, y1, x2, y2 = [
                float(value) for value in box.xyxy[0].tolist()
            ]
            detection = Detection2D()
            detection.header = header
            detection.bbox.center.position.x = (x1 + x2) / 2.0
            detection.bbox.center.position.y = (y1 + y2) / 2.0
            detection.bbox.size_x = max(0.0, x2 - x1)
            detection.bbox.size_y = max(0.0, y2 - y1)
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = CLASS_NAMES[class_id]
            hypothesis.hypothesis.score = confidence
            detection.results.append(hypothesis)
            detections.append(detection)
    return detections

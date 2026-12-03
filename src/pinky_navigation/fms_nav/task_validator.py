from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ValidationError(Exception):
    status: str
    reason: str

    def __str__(self) -> str:
        return self.reason


def validate_command(command: dict[str, Any], *, expected_robot_id: str) -> tuple[dict[str, Any], str]:
    if command.get("robot_id") != expected_robot_id:
        raise ValidationError("robot_mismatch", "robot_id does not match this robot")
    if command.get("execute") is not False:
        raise ValidationError("execute_refused", "TaskCommand.execute must be false")

    try:
        body = json.loads(str(command.get("canonical_payload") or ""))
    except json.JSONDecodeError as exc:
        raise ValidationError("rejected", f"canonical payload is not JSON: {exc.msg}") from exc
    if not isinstance(body, dict):
        raise ValidationError("rejected", "canonical payload must be an object")
    if body.get("execute") is not False:
        raise ValidationError("execute_refused", "canonical payload execute must be false")

    _require_text(body, "task_id")
    _require_text(body, "robot_id")
    if body["robot_id"] != expected_robot_id:
        raise ValidationError("robot_mismatch", "canonical robot_id does not match this robot")
    if str(command.get("task_id") or "") != body["task_id"]:
        raise ValidationError("rejected", "task_id does not match canonical payload")
    if str(command.get("robot_id") or "") != body["robot_id"]:
        raise ValidationError("rejected", "robot_id does not match canonical payload")

    for key in ("task_type", "map_id", "map_revision"):
        if str(command.get(key) or "") != str(body.get(key) or ""):
            raise ValidationError("rejected", f"{key} does not match canonical payload")

    goal = _point(body.get("goal"), "goal")
    start = _point(body.get("start"), "start")
    if _point_differs(command.get("goal"), goal):
        raise ValidationError("rejected", "goal does not match canonical payload")
    if _point_differs(command.get("start"), start):
        raise ValidationError("rejected", "start does not match canonical payload")
    if str(command.get("goal_label") or "") != str(goal.get("label") or ""):
        raise ValidationError("rejected", "goal label does not match canonical payload")

    waypoints = body.get("waypoints")
    if not isinstance(waypoints, list):
        raise ValidationError("rejected", "waypoints must be a list")
    encoded_waypoints = command.get("waypoints") or []
    if len(encoded_waypoints) != len(waypoints):
        raise ValidationError("rejected", "waypoint count does not match canonical payload")
    for index, (encoded, waypoint) in enumerate(zip(encoded_waypoints, waypoints)):
        parsed = _point(waypoint, f"waypoints[{index}]")
        if str(encoded.get("waypoint_id") or "") != str(parsed.get("waypoint_id") or ""):
            raise ValidationError("rejected", f"waypoint {index} id does not match canonical payload")
        if _point_differs(encoded, parsed):
            raise ValidationError("rejected", f"waypoint {index} coordinate does not match canonical payload")

    # payload_hash remains in the ROS message for wire compatibility, but the
    # robot intentionally treats it as opaque metadata. Structural and target
    # robot validation above remain active.
    return body, str(command.get("payload_hash") or "")


def _require_text(body: dict[str, Any], key: str) -> None:
    if not isinstance(body.get(key), str) or not body[key].strip():
        raise ValidationError("rejected", f"{key} is required")


def _point(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationError("rejected", f"{name} must be an object")
    try:
        x = float(value["x"])
        y = float(value["y"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationError("rejected", f"{name} requires numeric x and y") from exc
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValidationError("rejected", f"{name} x and y must be finite")
    return value


def _point_differs(left: Any, right: Any) -> bool:
    if not isinstance(left, dict) or not isinstance(right, dict):
        return True
    try:
        return abs(float(left["x"]) - float(right["x"])) > 1e-6 or abs(float(left["y"]) - float(right["y"])) > 1e-6
    except (KeyError, TypeError, ValueError):
        return True


from __future__ import annotations

import math
from typing import Any

from geometry_msgs.msg import PoseStamped


def start_distance(payload: dict[str, Any], current_xy: tuple[float, float]) -> float:
    start = payload.get("start") or {}
    return math.hypot(float(start["x"]) - current_xy[0], float(start["y"]) - current_xy[1])


def build_nav_poses(
    payload: dict[str, Any],
    *,
    current_xy: tuple[float, float],
    frame_id: str,
    stamp: Any,
) -> list[PoseStamped]:
    points = [dict(item) for item in (payload.get("waypoints") or [])]
    points.append(dict(payload["goal"]))
    poses: list[PoseStamped] = []

    for index, point in enumerate(points):
        x = float(point["x"])
        y = float(point["y"])
        yaw = _yaw_for_point(points, index, current_xy)
        pose = PoseStamped()
        pose.header.frame_id = frame_id
        pose.header.stamp = stamp
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.orientation.z = math.sin(yaw / 2.0)
        pose.pose.orientation.w = math.cos(yaw / 2.0)
        poses.append(pose)
    return poses


def _yaw_for_point(points: list[dict[str, Any]], index: int, current_xy: tuple[float, float]) -> float:
    point = points[index]
    if point.get("yaw") is not None:
        yaw = float(point["yaw"])
        if math.isfinite(yaw):
            return yaw
    if index + 1 < len(points):
        next_point = points[index + 1]
        return math.atan2(float(next_point["y"]) - float(point["y"]), float(next_point["x"]) - float(point["x"]))
    previous = current_xy if index == 0 else (float(points[index - 1]["x"]), float(points[index - 1]["y"]))
    return math.atan2(float(point["y"]) - previous[1], float(point["x"]) - previous[0])


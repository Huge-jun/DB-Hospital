from __future__ import annotations

from datetime import datetime
from typing import Any

from builtin_interfaces.msg import Time
from fms_msgs.msg import RobotStatus, TaskAck, TaskCancelAck, TaskResult


TOPIC_COMMAND = "/fms/task/command"
TOPIC_ACK = "/fms/task/ack"
TOPIC_EXECUTE = "/fms/task/execute"
TOPIC_RESULT = "/fms/task/result"
TOPIC_CANCEL = "/fms/task/cancel"
TOPIC_CANCEL_ACK = "/fms/task/cancel_ack"
TOPIC_STATUS = "/fms/robot/status"


def command_to_dict(msg: Any) -> dict[str, Any]:
    return {
        "task_id": msg.task_id,
        "robot_id": msg.robot_id,
        "task_type": msg.task_type,
        "map_id": msg.map_id,
        "map_revision": msg.map_revision,
        "goal_label": msg.goal_label,
        "start": {"x": msg.start.x, "y": msg.start.y},
        "goal": {"x": msg.goal.x, "y": msg.goal.y},
        "waypoints": [
            {
                "waypoint_id": item.waypoint_id,
                "x": item.pose.pose.position.x,
                "y": item.pose.pose.position.y,
                "orientation_is_planned": bool(item.orientation_is_planned),
            }
            for item in msg.waypoints
        ],
        "payload_hash": msg.payload_hash,
        "command_id": msg.command_id,
        "canonical_payload": msg.canonical_payload,
        "execute": bool(msg.execute),
    }


def execute_to_dict(msg: Any) -> dict[str, Any]:
    return {
        "execution_request_id": msg.execution_request_id,
        "task_id": msg.task_id,
        "robot_id": msg.robot_id,
        "payload_hash": msg.payload_hash,
        "requested_at": _iso_from_time(msg.requested_at),
    }


def cancel_to_dict(msg: Any) -> dict[str, Any]:
    return {
        "task_id": msg.task_id,
        "robot_id": msg.robot_id,
        "cancellation_request_id": msg.cancellation_request_id,
        "requested_at": _iso_from_time(msg.requested_at),
        "reason": msg.reason,
        "execute": bool(msg.execute),
    }


def task_ack_from_dict(body: dict[str, Any]) -> TaskAck:
    msg = TaskAck()
    msg.command_id = str(body.get("command_id") or "")
    msg.task_id = str(body.get("task_id") or "")
    msg.robot_id = str(body.get("robot_id") or "")
    msg.accepted = bool(body.get("accepted"))
    msg.status = str(body.get("status") or "")
    msg.reason = str(body.get("reason") or "")
    msg.payload_hash = str(body.get("payload_hash") or "")
    msg.received_at = _time_from_iso(str(body.get("received_at") or ""))
    msg.receiver_id = str(body.get("receiver_id") or "")
    return msg


def cancel_ack_from_dict(body: dict[str, Any]) -> TaskCancelAck:
    msg = TaskCancelAck()
    msg.task_id = str(body.get("task_id") or "")
    msg.robot_id = str(body.get("robot_id") or "")
    msg.cancellation_request_id = str(body.get("cancellation_request_id") or "")
    msg.accepted = bool(body.get("accepted"))
    msg.outcome = str(body.get("outcome") or "")
    msg.reason = str(body.get("reason") or "")
    msg.cancelled_at = _time_from_iso(str(body.get("cancelled_at") or ""))
    msg.receiver_id = str(body.get("receiver_id") or "")
    return msg


def result_from_dict(body: dict[str, Any]) -> TaskResult:
    msg = TaskResult()
    msg.execution_request_id = str(body.get("execution_request_id") or "")
    msg.task_id = str(body.get("task_id") or "")
    msg.robot_id = str(body.get("robot_id") or "")
    msg.outcome = str(body.get("outcome") or "")
    msg.reason = str(body.get("reason") or "")
    msg.completed_waypoint_count = int(body.get("completed_waypoint_count") or 0)
    msg.completed_at = _time_from_iso(str(body.get("completed_at") or ""))
    return msg


def robot_status(
    *,
    robot_id: str,
    domain_id: int,
    active_task_id: str,
    last_task_id: str,
    stamp: Time,
) -> RobotStatus:
    msg = RobotStatus()
    msg.robot_id = robot_id
    msg.ros_domain_id = domain_id
    msg.receiver_ready = True
    msg.task_execution_enabled = True
    msg.active_task_id = active_task_id
    msg.last_received_task_id = last_task_id
    msg.stamp = stamp
    return msg


def _time_from_iso(value: str) -> Time:
    stamp = Time()
    if not value:
        return stamp
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return stamp
    seconds = parsed.timestamp()
    stamp.sec = int(seconds)
    stamp.nanosec = int(round((seconds - int(seconds)) * 1_000_000_000))
    return stamp


def _iso_from_time(stamp: Any) -> str:
    seconds = float(stamp.sec) + float(stamp.nanosec) / 1_000_000_000
    return datetime.fromtimestamp(seconds).astimezone().isoformat() if seconds > 0 else ""


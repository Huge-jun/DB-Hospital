from __future__ import annotations

import math
import os
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import rclpy
from fms_msgs.msg import TaskCommand, TaskExecute, TaskCancel
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener

from fms_nav.audit_logger import AuditLogger
from fms_nav.execution_manager import ExecutionManager, ExecutionRequest
from fms_nav.fms_protocol import (
    TOPIC_ACK,
    TOPIC_CANCEL,
    TOPIC_CANCEL_ACK,
    TOPIC_COMMAND,
    TOPIC_EXECUTE,
    TOPIC_RESULT,
    TOPIC_STATUS,
    cancel_ack_from_dict,
    cancel_to_dict,
    command_to_dict,
    execute_to_dict,
    result_from_dict,
    robot_status,
    task_ack_from_dict,
)
from fms_nav.nav2_action_client import Nav2ActionRunner
from fms_nav.pose_converter import build_nav_poses
from fms_nav.task_store import RECEIVER_ID, TERMINAL_STATES, TaskStore, utc_now
from fms_nav.task_validator import ValidationError, validate_command


def reliable_qos(depth: int = 10) -> QoSProfile:
    return QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
        history=HistoryPolicy.KEEP_LAST,
        depth=depth,
    )


class FmsNav2Executor(Node):
    def __init__(self) -> None:
        super().__init__("fms_nav2_executor")
        default_robot_id = os.environ.get("FMS_RECEIVER_ROBOT_ID", "")
        default_domain_id = int(os.environ.get("ROS_DOMAIN_ID", "0"))
        self.declare_parameter("robot_id", default_robot_id)
        self.declare_parameter("ros_domain_id", default_domain_id)
        self.declare_parameter("data_dir", "")
        self.declare_parameter("global_frame", "map")
        self.declare_parameter("robot_base_frame", "base_footprint")
        self.declare_parameter("expected_map_id", "")
        self.declare_parameter("expected_map_revision", "")
        self.declare_parameter("nav2_server_timeout", 20.0)
        self.declare_parameter("max_queue_size", 10)
        self.declare_parameter("allow_retry", False)
        self.declare_parameter("navigate_to_pose_action", "navigate_to_pose")
        self.declare_parameter("navigate_through_poses_action", "navigate_through_poses")

        self.robot_id = str(self.get_parameter("robot_id").value)
        self.domain_id = int(self.get_parameter("ros_domain_id").value)
        if not self.robot_id:
            raise RuntimeError("robot_id parameter or FMS_RECEIVER_ROBOT_ID is required")
        data_dir_value = str(self.get_parameter("data_dir").value)
        default_data_dir = (
            Path.home()
            / "pinky_pro"
            / "src"
            / "pinky_pro"
            / "pinky_navigation"
            / "fms_task_receiver"
        )
        data_dir = Path(data_dir_value).expanduser() if data_dir_value else default_data_dir
        self.global_frame = str(self.get_parameter("global_frame").value)
        self.robot_base_frame = str(self.get_parameter("robot_base_frame").value)
        self.expected_map_id = str(self.get_parameter("expected_map_id").value)
        self.expected_map_revision = str(self.get_parameter("expected_map_revision").value)
        self.nav2_server_timeout = float(self.get_parameter("nav2_server_timeout").value)
        self.allow_retry = bool(self.get_parameter("allow_retry").value)

        self.store = TaskStore(data_dir)
        self.audit = AuditLogger(
            data_dir / "events.jsonl",
            node_name=self.get_name(),
            robot_id=self.robot_id,
            domain_id=self.domain_id,
        )
        self.execution_audit = AuditLogger(
            data_dir / "execution_events.jsonl",
            node_name=self.get_name(),
            robot_id=self.robot_id,
            domain_id=self.domain_id,
        )
        self.manager = ExecutionManager(int(self.get_parameter("max_queue_size").value))
        self.last_task_id = ""
        self._cancel_requested_task_id = ""
        self._last_status_signature: tuple[str, str] | None = None
        self._last_feedback_write_ns = 0

        qos = reliable_qos()
        self.ack_pub = self.create_publisher(self._message_type("TaskAck"), TOPIC_ACK, qos)
        self.cancel_ack_pub = self.create_publisher(self._message_type("TaskCancelAck"), TOPIC_CANCEL_ACK, qos)
        self.result_pub = self.create_publisher(self._message_type("TaskResult"), TOPIC_RESULT, qos)
        self.status_pub = self.create_publisher(self._message_type("RobotStatus"), TOPIC_STATUS, qos)
        self.create_subscription(TaskCommand, TOPIC_COMMAND, self._on_command, qos)
        self.create_subscription(TaskExecute, TOPIC_EXECUTE, self._on_execute, qos)
        self.create_subscription(TaskCancel, TOPIC_CANCEL, self._on_cancel, qos)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=False)
        self.nav2 = Nav2ActionRunner(
            self,
            navigate_to_pose=str(self.get_parameter("navigate_to_pose_action").value),
            navigate_through_poses=str(self.get_parameter("navigate_through_poses_action").value),
        )
        self.create_timer(0.2, self._pump_execution_queue)
        self.create_timer(1.0, self._publish_status)

        self._audit(
            self.audit,
            "executor_started",
            data={"data_dir": str(data_dir), "execution_enabled": True},
        )
        for state in self.store.interrupt_incomplete():
            self._publish_result(state)
        self.get_logger().info(
            f"FMS Nav2 executor started: robot_id={self.robot_id}, "
            f"domain_id={self.domain_id}, data_dir={data_dir}"
        )

    @staticmethod
    def _message_type(name: str) -> Any:
        from fms_msgs import msg
        return getattr(msg, name)

    def _on_command(self, msg: TaskCommand) -> None:
        command = command_to_dict(msg)
        self._audit(
            self.audit,
            "task_command_received",
            direction="received",
            topic=TOPIC_COMMAND,
            message_type="fms_msgs/msg/TaskCommand",
            data=command,
        )
        try:
            body, reported_payload_hash = validate_command(
                command, expected_robot_id=self.robot_id
            )
            ack = self.store.store_task(
                body,
                reported_payload_hash=reported_payload_hash,
                command_id=msg.command_id,
            )
            self.last_task_id = msg.task_id
        except ValidationError as exc:
            ack = self._task_ack_body(command, accepted=False, status=exc.status, reason=exc.reason)
        except (OSError, ValueError) as exc:
            ack = self._task_ack_body(command, accepted=False, status="rejected", reason=str(exc))
        self.ack_pub.publish(task_ack_from_dict(ack))
        self._audit(
            self.audit,
            "task_ack_published",
            direction="sent",
            topic=TOPIC_ACK,
            message_type="fms_msgs/msg/TaskAck",
            data=ack,
        )
        self.get_logger().info(
            f"TaskCommand task_id={msg.task_id}: accepted={ack['accepted']}, "
            f"status={ack['status']}, reason={ack['reason']}"
        )

    def _on_execute(self, msg: TaskExecute) -> None:
        request = execute_to_dict(msg)
        self._audit(
            self.audit,
            "task_execute_received",
            direction="received",
            topic=TOPIC_EXECUTE,
            message_type="fms_msgs/msg/TaskExecute",
            data=request,
        )
        task_id = msg.task_id
        request_id = msg.execution_request_id
        if msg.robot_id != self.robot_id:
            self._reject_execute(request, "robot_id does not match this robot")
            return
        if not request_id:
            self._reject_execute(request, "execution_request_id is required")
            return
        try:
            stored = self.store.load_task(task_id)
        except (FileNotFoundError, OSError, ValueError) as exc:
            self._reject_execute(request, str(exc))
            return
        previous = self.store.load_execution(task_id)
        if previous is not None:
            if previous.get("execution_request_id") == request_id:
                if previous.get("state") in TERMINAL_STATES:
                    self._publish_result(previous)
                else:
                    self.get_logger().info(f"Ignoring duplicate active TaskExecute for {task_id}")
                return
            if previous.get("state") not in TERMINAL_STATES or not self.allow_retry:
                self._reject_execute(request, f"task already has execution state {previous.get('state', 'UNKNOWN')}")
                return
        if self.manager.has_task(task_id):
            self._reject_execute(request, "task is already queued or running")
            return

        payload = stored.get("payload") or {}
        if self.expected_map_id and str(payload.get("map_id") or "") != self.expected_map_id:
            self._reject_execute(request, "map_id does not match the configured map")
            return
        if self.expected_map_revision and str(payload.get("map_revision") or "") != self.expected_map_revision:
            self._reject_execute(request, "map_revision does not match the configured map")
            return

        queued = ExecutionRequest(
            execution_request_id=request_id,
            task_id=task_id,
            robot_id=msg.robot_id,
            payload_hash=msg.payload_hash,
            payload=payload,
            queued_monotonic=time.monotonic(),
        )
        try:
            self.manager.enqueue(queued)
        except ValueError as exc:
            self._reject_execute(request, str(exc))
            return
        self.store.write_execution(task_id, self._state_for(queued, "QUEUED", queued_at=utc_now()))
        self._audit(
            self.execution_audit,
            "task_queued",
            data={"task_id": task_id, "execution_request_id": request_id},
        )
        self.get_logger().info(f"TaskExecute queued: task_id={task_id}, request_id={request_id}")

    def _on_cancel(self, msg: TaskCancel) -> None:
        request = cancel_to_dict(msg)
        self._audit(
            self.audit,
            "task_cancel_received",
            direction="received",
            topic=TOPIC_CANCEL,
            message_type="fms_msgs/msg/TaskCancel",
            data=request,
        )
        if msg.robot_id != self.robot_id:
            self._publish_cancel_ack(msg, False, "robot_mismatch", "robot_id does not match this robot")
            return
        if msg.execute:
            self._publish_cancel_ack(msg, False, "execute_refused", "TaskCancel.execute must be false")
            return
        try:
            self.store.load_task(msg.task_id)
        except (FileNotFoundError, OSError, ValueError) as exc:
            self._publish_cancel_ack(msg, False, "not_stored", str(exc))
            return

        active = self.manager.active
        if active is not None and active.task_id == msg.task_id:
            self._cancel_requested_task_id = msg.task_id
            state = self._state_for(active, "CANCEL_REQUESTED", reason=msg.reason)
            state["cancellation_request_id"] = msg.cancellation_request_id
            self.store.write_execution(msg.task_id, state)
            self.nav2.cancel()
            self._publish_cancel_ack(msg, True, "cancel_requested", msg.reason)
            return

        queued = self.manager.cancel_queued(msg.task_id)
        if queued is not None:
            self._finish_without_nav(queued, "CANCELLED", msg.reason or "cancelled before Nav2 execution")
            self._publish_cancel_ack(msg, True, "cancelled", msg.reason)
            return

        previous = self.store.load_execution(msg.task_id)
        if previous is not None and previous.get("state") in TERMINAL_STATES:
            self._publish_cancel_ack(msg, True, "already_terminal", str(previous.get("state") or ""))
            return

        state = {
            "execution_request_id": "",
            "task_id": msg.task_id,
            "robot_id": self.robot_id,
            "payload_hash": "",
            "state": "CANCELLED",
            "outcome": "CANCELLED",
            "reason": msg.reason or "cancelled before execution approval",
            "completed_waypoint_count": 0,
            "completed_at": utc_now(),
            "cancellation_request_id": msg.cancellation_request_id,
        }
        self.store.write_execution(msg.task_id, state)
        self._publish_result(state)
        self._publish_cancel_ack(msg, True, "cancelled", msg.reason)

    def _pump_execution_queue(self) -> None:
        if self.manager.active is not None or self.nav2.busy:
            return
        request = self.manager.peek()
        if request is None:
            return
        elapsed = time.monotonic() - request.queued_monotonic
        pose_count = len(request.payload.get("waypoints") or []) + 1
        if not self.nav2.server_ready(pose_count):
            if elapsed >= self.nav2_server_timeout:
                request = self.manager.activate_next()
                if request is not None:
                    self._finish_without_nav(request, "FAILED", "Nav2 action server is unavailable")
            return

        current_pose = self._current_pose()
        if current_pose is None:
            if elapsed >= self.nav2_server_timeout:
                request = self.manager.activate_next()
                if request is not None:
                    self._finish_without_nav(request, "FAILED", "map to robot transform is unavailable")
            return
        current_xy = (current_pose[0], current_pose[1])
        resolved_at = utc_now()
        resolved_start = {
            "x": current_pose[0],
            "y": current_pose[1],
            "yaw": current_pose[2],
            "frame_id": self.global_frame,
            "source": "robot_tf",
            "resolved_at": resolved_at,
        }
        execution_payload = deepcopy(request.payload)
        execution_payload["start"] = deepcopy(resolved_start)
        try:
            poses = build_nav_poses(
                execution_payload,
                current_xy=current_xy,
                frame_id=self.global_frame,
                stamp=self.get_clock().now().to_msg(),
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            request = self.manager.activate_next()
            if request is not None:
                self._finish_without_nav(request, "REJECTED", f"invalid navigation pose: {exc}")
            return

        request = self.manager.activate_next()
        if request is None:
            return
        request.payload = execution_payload
        try:
            self.store.write_execution_start(
                request.task_id,
                payload=execution_payload,
                start=resolved_start,
            )
        except (OSError, ValueError) as exc:
            self._finish_without_nav(request, "FAILED", f"failed to store execution start: {exc}")
            return
        self.store.write_execution(request.task_id, self._state_for(request, "STARTING", started_at=utc_now()))
        sent = self.nav2.send(
            poses,
            feedback_callback=self._on_navigation_feedback,
            accepted_callback=self._on_navigation_accepted,
            done_callback=self._on_navigation_done,
        )
        if not sent:
            self._finish_without_nav(request, "FAILED", "failed to submit Nav2 goal")

    def _on_navigation_accepted(self) -> None:
        request = self.manager.active
        if request is None:
            return
        self.store.write_execution(request.task_id, self._state_for(request, "RUNNING", started_at=utc_now()))
        self._audit(
            self.execution_audit,
            "navigation_started",
            data={"task_id": request.task_id, "execution_request_id": request.execution_request_id},
        )
        self.get_logger().info(f"Nav2 accepted task {request.task_id}")
        if self._cancel_requested_task_id == request.task_id:
            self.nav2.cancel()

    def _on_navigation_feedback(self, feedback_message: Any) -> None:
        request = self.manager.active
        if request is None:
            return
        feedback = feedback_message.feedback
        total = len(request.payload.get("waypoints") or []) + 1
        remaining = getattr(feedback, "number_of_poses_remaining", None)
        if remaining is not None:
            request.completed_waypoint_count = max(0, min(total, total - int(remaining)))
        now_ns = self.get_clock().now().nanoseconds
        if now_ns - self._last_feedback_write_ns < 1_000_000_000:
            return
        self._last_feedback_write_ns = now_ns
        state = self._state_for(request, "RUNNING")
        distance = getattr(feedback, "distance_remaining", None)
        if distance is not None and math.isfinite(float(distance)):
            state["distance_remaining"] = float(distance)
        self.store.write_execution(request.task_id, state)

    def _on_navigation_done(self, outcome: str, reason: str) -> None:
        request = self.manager.active
        if request is None:
            return
        if self._cancel_requested_task_id == request.task_id and outcome != "SUCCEEDED":
            outcome = "CANCELLED"
            reason = reason or "cancelled by FMS"
        if outcome == "SUCCEEDED":
            request.completed_waypoint_count = len(request.payload.get("waypoints") or []) + 1
        self._finish_without_nav(request, outcome, reason)

    def _finish_without_nav(self, request: ExecutionRequest, outcome: str, reason: str) -> None:
        state = self._state_for(
            request,
            outcome,
            outcome=outcome,
            reason=reason,
            completed_at=utc_now(),
        )
        self.store.write_execution(request.task_id, state)
        self._publish_result(state)
        self._audit(
            self.execution_audit,
            "navigation_finished",
            data=state,
        )
        if self.manager.active is request:
            self.manager.finish_active()
        self._cancel_requested_task_id = ""
        self.get_logger().info(f"TaskResult task_id={request.task_id}: {outcome} {reason}")

    def _reject_execute(self, request: dict[str, Any], reason: str) -> None:
        state = {
            "execution_request_id": str(request.get("execution_request_id") or ""),
            "task_id": str(request.get("task_id") or ""),
            "robot_id": str(request.get("robot_id") or ""),
            "payload_hash": str(request.get("payload_hash") or ""),
            "state": "REJECTED",
            "outcome": "REJECTED",
            "reason": reason,
            "completed_waypoint_count": 0,
            "completed_at": utc_now(),
        }
        self._publish_result(state)
        self.get_logger().warning(f"TaskExecute rejected: task_id={state['task_id']}, reason={reason}")

    def _publish_result(self, state: dict[str, Any]) -> None:
        body = {
            "execution_request_id": str(state.get("execution_request_id") or ""),
            "task_id": str(state.get("task_id") or ""),
            "robot_id": str(state.get("robot_id") or self.robot_id),
            "outcome": str(state.get("outcome") or state.get("state") or "FAILED"),
            "reason": str(state.get("reason") or ""),
            "completed_waypoint_count": int(state.get("completed_waypoint_count") or 0),
            "completed_at": str(state.get("completed_at") or utc_now()),
        }
        self.result_pub.publish(result_from_dict(body))
        self._audit(
            self.audit,
            "task_result_published",
            direction="sent",
            topic=TOPIC_RESULT,
            message_type="fms_msgs/msg/TaskResult",
            data=body,
        )

    def _publish_cancel_ack(self, msg: TaskCancel, accepted: bool, outcome: str, reason: str) -> None:
        body = {
            "task_id": msg.task_id,
            "robot_id": msg.robot_id,
            "cancellation_request_id": msg.cancellation_request_id,
            "accepted": accepted,
            "outcome": outcome,
            "reason": reason,
            "cancelled_at": utc_now(),
            "receiver_id": RECEIVER_ID,
        }
        self.cancel_ack_pub.publish(cancel_ack_from_dict(body))
        self._audit(
            self.audit,
            "task_cancel_ack_published",
            direction="sent",
            topic=TOPIC_CANCEL_ACK,
            message_type="fms_msgs/msg/TaskCancelAck",
            data=body,
        )

    def _publish_status(self) -> None:
        active_task_id = self.manager.active.task_id if self.manager.active is not None else ""
        stamp = self.get_clock().now().to_msg()
        msg = robot_status(
            robot_id=self.robot_id,
            domain_id=self.domain_id,
            active_task_id=active_task_id,
            last_task_id=self.last_task_id,
            stamp=stamp,
        )
        self.status_pub.publish(msg)
        body = {
            "robot_id": self.robot_id,
            "ros_domain_id": self.domain_id,
            "receiver_ready": True,
            "task_execution_enabled": True,
            "active_task_id": active_task_id,
            "last_received_task_id": self.last_task_id,
            "stamp": datetime.now(timezone.utc).isoformat(),
        }
        self.store.write_robot_status(body)
        signature = (active_task_id, self.last_task_id)
        if signature != self._last_status_signature:
            self._last_status_signature = signature
            self._audit(
                self.audit,
                "robot_status_published",
                direction="sent",
                topic=TOPIC_STATUS,
                message_type="fms_msgs/msg/RobotStatus",
                data=body,
            )

    def _current_pose(self) -> tuple[float, float, float] | None:
        try:
            transform = self.tf_buffer.lookup_transform(self.global_frame, self.robot_base_frame, Time())
        except TransformException:
            return None
        rotation = transform.transform.rotation
        yaw = math.atan2(
            2.0 * (rotation.w * rotation.z + rotation.x * rotation.y),
            1.0 - 2.0 * (rotation.y * rotation.y + rotation.z * rotation.z),
        )
        return (
            float(transform.transform.translation.x),
            float(transform.transform.translation.y),
            yaw,
        )

    def _state_for(self, request: ExecutionRequest, state: str, **extra: Any) -> dict[str, Any]:
        value = {
            "execution_request_id": request.execution_request_id,
            "task_id": request.task_id,
            "robot_id": request.robot_id,
            "payload_hash": request.payload_hash,
            "state": state,
            "completed_waypoint_count": request.completed_waypoint_count,
        }
        value.update(extra)
        return value

    @staticmethod
    def _task_ack_body(command: dict[str, Any], *, accepted: bool, status: str, reason: str) -> dict[str, Any]:
        return {
            "command_id": str(command.get("command_id") or ""),
            "task_id": str(command.get("task_id") or ""),
            "robot_id": str(command.get("robot_id") or ""),
            "accepted": accepted,
            "status": status,
            "reason": reason,
            "payload_hash": str(command.get("payload_hash") or ""),
            "received_at": utc_now(),
            "receiver_id": RECEIVER_ID,
        }

    def _audit(self, logger: AuditLogger, event: str, **kwargs: Any) -> None:
        try:
            logger.write(event, **kwargs)
        except OSError as exc:
            self.get_logger().error(f"Failed to write audit event {event}: {exc}")


def main() -> int:
    rclpy.init()
    node = FmsNav2Executor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


from __future__ import annotations

from collections.abc import Callable
from typing import Any

from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateThroughPoses, NavigateToPose
from rclpy.action import ActionClient


class Nav2ActionRunner:
    def __init__(self, node: Any, *, navigate_to_pose: str, navigate_through_poses: str) -> None:
        self._node = node
        self._to_pose = ActionClient(node, NavigateToPose, navigate_to_pose)
        self._through_poses = ActionClient(node, NavigateThroughPoses, navigate_through_poses)
        self._goal_handle = None
        self._pending = False
        self._done_callback: Callable[[str, str], None] | None = None
        self._accepted_callback: Callable[[], None] | None = None

    @property
    def busy(self) -> bool:
        return self._pending or self._goal_handle is not None

    def server_ready(self, pose_count: int) -> bool:
        client = self._to_pose if pose_count == 1 else self._through_poses
        return client.server_is_ready()

    def send(
        self,
        poses: list[Any],
        *,
        feedback_callback: Callable[[Any], None],
        accepted_callback: Callable[[], None],
        done_callback: Callable[[str, str], None],
    ) -> bool:
        if self.busy or not poses:
            return False
        self._done_callback = done_callback
        self._accepted_callback = accepted_callback
        self._pending = True

        if len(poses) == 1:
            goal = NavigateToPose.Goal()
            goal.pose = poses[0]
            future = self._to_pose.send_goal_async(goal, feedback_callback=feedback_callback)
        else:
            goal = NavigateThroughPoses.Goal()
            goal.poses = poses
            future = self._through_poses.send_goal_async(goal, feedback_callback=feedback_callback)
        future.add_done_callback(self._on_goal_response)
        return True

    def cancel(self) -> bool:
        if self._goal_handle is None:
            return False
        self._goal_handle.cancel_goal_async()
        return True

    def _on_goal_response(self, future: Any) -> None:
        self._pending = False
        try:
            goal_handle = future.result()
        except Exception as exc:  # rclpy futures surface middleware errors here
            self._finish("FAILED", f"Nav2 goal request failed: {exc}")
            return
        if not goal_handle.accepted:
            self._finish("FAILED", "Nav2 rejected the goal")
            return
        self._goal_handle = goal_handle
        if self._accepted_callback is not None:
            self._accepted_callback()
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._on_result)

    def _on_result(self, future: Any) -> None:
        try:
            wrapped = future.result()
            status = wrapped.status
            result = wrapped.result
        except Exception as exc:
            self._finish("FAILED", f"Nav2 result failed: {exc}")
            return

        if status == GoalStatus.STATUS_SUCCEEDED:
            outcome = "SUCCEEDED"
        elif status == GoalStatus.STATUS_CANCELED:
            outcome = "CANCELLED"
        else:
            outcome = "FAILED"
        reason = str(getattr(result, "error_msg", "") or "")
        error_code = getattr(result, "error_code", 0)
        if not reason and error_code:
            reason = f"Nav2 error code {error_code}"
        if not reason and outcome == "FAILED":
            reason = f"Nav2 action ended with status {status}"
        self._finish(outcome, reason)

    def _finish(self, outcome: str, reason: str) -> None:
        callback = self._done_callback
        self._goal_handle = None
        self._pending = False
        self._done_callback = None
        self._accepted_callback = None
        if callback is not None:
            callback(outcome, reason)


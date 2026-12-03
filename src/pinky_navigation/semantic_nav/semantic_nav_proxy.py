"""Transparent Nav2 action proxy that safely pauses for people."""

from __future__ import annotations

from copy import deepcopy
import json
import threading
import time
from typing import Any

from action_msgs.msg import GoalStatus

from nav2_msgs.action import NavigateThroughPoses, NavigateToPose

import rclpy
from rclpy.action import ActionClient, ActionServer
from rclpy.action import CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from std_msgs.msg import Bool, Empty, String


class SemanticNavProxy(Node):
    """Keep caller goals alive while pausing the underlying Nav2 action."""

    def __init__(self) -> None:
        """Create public action servers and private raw Nav2 clients."""
        super().__init__('semantic_nav_proxy')
        self.declare_parameter('navigate_to_pose_action', 'navigate_to_pose')
        self.declare_parameter(
            'navigate_through_poses_action', 'navigate_through_poses'
        )
        self.declare_parameter(
            'raw_navigate_to_pose_action', 'navigate_to_pose_raw'
        )
        self.declare_parameter(
            'raw_navigate_through_poses_action',
            'navigate_through_poses_raw',
        )
        self.declare_parameter(
            'person_on_path_topic', '/semantic_perception/person_on_path'
        )
        self.declare_parameter(
            'detector_status_topic', '/semantic_perception/detector_status'
        )
        self.declare_parameter(
            'fusion_health_topic', '/semantic_perception/fusion_healthy'
        )
        self.declare_parameter(
            'person_alert_topic', '/semantic_navigation/person_alert'
        )
        self.declare_parameter(
            'state_topic', '/semantic_navigation/state'
        )
        self.declare_parameter('detector_timeout_seconds', 5.0)
        self.declare_parameter('fusion_timeout_seconds', 2.0)
        self.declare_parameter('nav2_server_timeout_seconds', 20.0)
        self.declare_parameter('fail_closed_on_detector_timeout', True)

        self._callback_group = ReentrantCallbackGroup()
        self._state_lock = threading.Lock()
        self._goal_lock = threading.Lock()
        self._goal_reserved = False
        self._person_on_path = False
        self._detector_ok = False
        self._last_detector_status = 0.0
        self._fusion_healthy = False
        self._last_fusion_health = 0.0
        self._remaining_poses = 0
        self._raw_goal_handle = None

        self._state_pub = self.create_publisher(
            String, str(self.get_parameter('state_topic').value), 10
        )
        self._alert_pub = self.create_publisher(
            Empty, str(self.get_parameter('person_alert_topic').value), 10
        )
        self.create_subscription(
            Bool,
            str(self.get_parameter('person_on_path_topic').value),
            self._on_person_on_path,
            10,
        )
        self.create_subscription(
            String,
            str(self.get_parameter('detector_status_topic').value),
            self._on_detector_status,
            10,
        )
        self.create_subscription(
            Bool,
            str(self.get_parameter('fusion_health_topic').value),
            self._on_fusion_health,
            10,
        )

        self._to_pose_client = ActionClient(
            self,
            NavigateToPose,
            str(self.get_parameter('raw_navigate_to_pose_action').value),
            callback_group=self._callback_group,
        )
        self._through_poses_client = ActionClient(
            self,
            NavigateThroughPoses,
            str(
                self.get_parameter(
                    'raw_navigate_through_poses_action'
                ).value
            ),
            callback_group=self._callback_group,
        )
        self._to_pose_server = ActionServer(
            self,
            NavigateToPose,
            str(self.get_parameter('navigate_to_pose_action').value),
            execute_callback=self._execute_to_pose,
            goal_callback=self._on_goal,
            cancel_callback=self._on_cancel,
            callback_group=self._callback_group,
        )
        self._through_poses_server = ActionServer(
            self,
            NavigateThroughPoses,
            str(self.get_parameter('navigate_through_poses_action').value),
            execute_callback=self._execute_through_poses,
            goal_callback=self._on_goal,
            cancel_callback=self._on_cancel,
            callback_group=self._callback_group,
        )
        self._publish_state('READY', '')
        self.get_logger().info(
            'Semantic Nav2 proxy ready: public actions -> *_raw actions'
        )

    def _on_person_on_path(self, message: Bool) -> None:
        with self._state_lock:
            self._person_on_path = bool(message.data)

    def _on_detector_status(self, message: String) -> None:
        try:
            status = json.loads(message.data)
            ok = bool(status.get('ok'))
        except (json.JSONDecodeError, AttributeError, TypeError):
            ok = False
        with self._state_lock:
            self._detector_ok = ok
            self._last_detector_status = time.monotonic()

    def _on_fusion_health(self, message: Bool) -> None:
        with self._state_lock:
            self._fusion_healthy = bool(message.data)
            self._last_fusion_health = time.monotonic()

    def _on_goal(self, _goal_request: Any) -> GoalResponse:
        with self._goal_lock:
            if self._goal_reserved:
                self.get_logger().warning(
                    'Rejecting a second navigation goal while one is active'
                )
                return GoalResponse.REJECT
            self._goal_reserved = True
        return GoalResponse.ACCEPT

    def _on_cancel(self, _goal_handle: Any) -> CancelResponse:
        return CancelResponse.ACCEPT

    def _execute_to_pose(self, goal_handle: Any):
        return self._execute_proxy(
            goal_handle,
            NavigateToPose,
            self._to_pose_client,
            'navigate_to_pose',
        )

    def _execute_through_poses(self, goal_handle: Any):
        return self._execute_proxy(
            goal_handle,
            NavigateThroughPoses,
            self._through_poses_client,
            'navigate_through_poses',
        )

    def _execute_proxy(
        self,
        goal_handle: Any,
        action_type: Any,
        client: ActionClient,
        action_name: str,
    ):
        current_goal = deepcopy(goal_handle.request)
        self._remaining_poses = len(getattr(current_goal, 'poses', []))
        try:
            if not client.wait_for_server(
                timeout_sec=float(
                    self.get_parameter('nav2_server_timeout_seconds').value
                )
            ):
                return self._abort(
                    goal_handle,
                    action_type,
                    f'raw Nav2 server unavailable for {action_name}',
                )

            while rclpy.ok():
                if goal_handle.is_cancel_requested:
                    return self._cancel_external(goal_handle, action_type)

                wait_result = self._wait_until_safe(goal_handle, action_type)
                if wait_result is not None:
                    return wait_result

                send_future = client.send_goal_async(
                    current_goal,
                    feedback_callback=lambda message: self._relay_feedback(
                        goal_handle, message
                    ),
                )
                if not self._wait_future(send_future, 10.0):
                    return self._abort(
                        goal_handle,
                        action_type,
                        'timed out sending raw Nav2 goal',
                    )
                raw_goal_handle = send_future.result()
                if raw_goal_handle is None or not raw_goal_handle.accepted:
                    return self._abort(
                        goal_handle,
                        action_type,
                        'raw Nav2 server rejected the goal',
                    )
                self._raw_goal_handle = raw_goal_handle
                self._publish_state('RUNNING', action_name)
                result_future = raw_goal_handle.get_result_async()

                pause_requested = False
                while rclpy.ok() and not result_future.done():
                    if goal_handle.is_cancel_requested:
                        self._cancel_raw_goal(raw_goal_handle, result_future)
                        return self._cancel_external(goal_handle, action_type)
                    if self._pause_reason():
                        self._cancel_raw_goal(raw_goal_handle, result_future)
                        current_goal = self._remaining_goal(
                            current_goal, action_type
                        )
                        pause_requested = True
                        break
                    time.sleep(0.05)

                self._raw_goal_handle = None
                if pause_requested:
                    continue
                if not result_future.done():
                    return self._abort(
                        goal_handle,
                        action_type,
                        'raw Nav2 result was interrupted',
                    )
                wrapped = result_future.result()
                if wrapped.status == GoalStatus.STATUS_SUCCEEDED:
                    goal_handle.succeed()
                    self._publish_state('SUCCEEDED', action_name)
                    return wrapped.result
                if wrapped.status == GoalStatus.STATUS_CANCELED:
                    if goal_handle.is_cancel_requested:
                        return self._cancel_external(goal_handle, action_type)
                    return self._abort(
                        goal_handle,
                        action_type,
                        'raw Nav2 goal was cancelled unexpectedly',
                    )
                reason = getattr(wrapped.result, 'error_msg', '')
                if not reason:
                    reason = f'raw Nav2 status {wrapped.status}'
                reason = str(reason)
                goal_handle.abort()
                self._publish_state('FAILED', reason)
                return wrapped.result

            return self._abort(
                goal_handle, action_type, 'ROS shutdown during navigation'
            )
        finally:
            self._raw_goal_handle = None
            with self._goal_lock:
                self._goal_reserved = False

    def _wait_until_safe(self, goal_handle: Any, action_type: Any):
        alerted = False
        last_reason = ''
        while rclpy.ok():
            if goal_handle.is_cancel_requested:
                return self._cancel_external(goal_handle, action_type)
            reason = self._pause_reason()
            if not reason:
                if last_reason:
                    self._publish_state('RESUMING', last_reason)
                return None
            if reason != last_reason:
                self._publish_state('WAITING', reason)
                last_reason = reason
            if reason == 'person_on_path' and not alerted:
                self._alert_pub.publish(Empty())
                alerted = True
            time.sleep(0.05)
        return self._abort(
            goal_handle, action_type, 'ROS shutdown while waiting'
        )

    def _pause_reason(self) -> str:
        with self._state_lock:
            person_on_path = self._person_on_path
            detector_ok = self._detector_ok
            status_age = time.monotonic() - self._last_detector_status
            fusion_healthy = self._fusion_healthy
            fusion_age = time.monotonic() - self._last_fusion_health
        if person_on_path:
            return 'person_on_path'
        if bool(
            self.get_parameter('fail_closed_on_detector_timeout').value
        ):
            timeout = float(
                self.get_parameter('detector_timeout_seconds').value
            )
            if not detector_ok or status_age > timeout:
                return 'perception_unavailable'
            fusion_timeout = float(
                self.get_parameter('fusion_timeout_seconds').value
            )
            if not fusion_healthy or fusion_age > fusion_timeout:
                return 'perception_unavailable'
        return ''

    def _relay_feedback(self, goal_handle: Any, feedback_message: Any) -> None:
        feedback = feedback_message.feedback
        remaining = getattr(feedback, 'number_of_poses_remaining', None)
        if remaining is not None:
            self._remaining_poses = int(remaining)
        try:
            goal_handle.publish_feedback(feedback)
        except RuntimeError:
            pass

    def _remaining_goal(self, current_goal: Any, action_type: Any):
        if action_type is not NavigateThroughPoses:
            return deepcopy(current_goal)
        remaining = self._remaining_poses
        if remaining <= 0 or remaining >= len(current_goal.poses):
            return deepcopy(current_goal)
        resumed = deepcopy(current_goal)
        resumed.poses = list(resumed.poses[-remaining:])
        return resumed

    def _cancel_raw_goal(
        self, raw_goal_handle: Any, result_future: Any
    ) -> None:
        cancel_future = raw_goal_handle.cancel_goal_async()
        self._wait_future(cancel_future, 3.0)
        self._wait_future(result_future, 3.0)

    @staticmethod
    def _wait_future(future: Any, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        return future.done()

    def _cancel_external(self, goal_handle: Any, action_type: Any):
        if goal_handle.is_active:
            goal_handle.canceled()
        self._publish_state('CANCELLED', '')
        return action_type.Result()

    def _abort(
        self,
        goal_handle: Any,
        action_type: Any,
        reason: str,
    ):
        if goal_handle.is_active:
            goal_handle.abort()
        result = action_type.Result()
        result.error_msg = reason
        self._publish_state('FAILED', reason)
        return result

    def _publish_state(self, state: str, reason: str) -> None:
        message = String()
        message.data = json.dumps(
            {'state': state, 'reason': reason}, ensure_ascii=False
        )
        self._state_pub.publish(message)


def main(args=None) -> int:
    """Run the semantic Nav2 action proxy."""
    rclpy.init(args=args)
    node = SemanticNavProxy()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

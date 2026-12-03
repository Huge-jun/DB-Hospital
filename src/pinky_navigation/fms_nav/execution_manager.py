from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass
class ExecutionRequest:
    execution_request_id: str
    task_id: str
    robot_id: str
    payload_hash: str
    payload: dict[str, Any]
    queued_monotonic: float
    completed_waypoint_count: int = 0


class ExecutionManager:
    def __init__(self, max_queue_size: int) -> None:
        self.max_queue_size = max_queue_size
        self.queue: deque[ExecutionRequest] = deque()
        self.active: ExecutionRequest | None = None

    def enqueue(self, request: ExecutionRequest) -> None:
        if len(self.queue) >= self.max_queue_size:
            raise ValueError("execution queue is full")
        self.queue.append(request)

    def peek(self) -> ExecutionRequest | None:
        return self.queue[0] if self.queue else None

    def activate_next(self) -> ExecutionRequest | None:
        if self.active is not None or not self.queue:
            return None
        self.active = self.queue.popleft()
        return self.active

    def finish_active(self) -> ExecutionRequest | None:
        previous = self.active
        self.active = None
        return previous

    def cancel_queued(self, task_id: str) -> ExecutionRequest | None:
        for request in tuple(self.queue):
            if request.task_id == task_id:
                self.queue.remove(request)
                return request
        return None

    def has_task(self, task_id: str) -> bool:
        return (self.active is not None and self.active.task_id == task_id) or any(
            request.task_id == task_id for request in self.queue
        )


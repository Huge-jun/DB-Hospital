from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


RECEIVER_ID = "pinky-fms-nav2-executor"
TERMINAL_STATES = {"SUCCEEDED", "FAILED", "CANCELLED", "REJECTED", "INTERRUPTED"}
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.:-]+$")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TaskStore:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.inbox_dir = data_dir / "inbox"
        self.execution_dir = data_dir / "execution"
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.execution_dir.mkdir(parents=True, exist_ok=True)

    def store_task(
        self,
        body: dict[str, Any],
        *,
        reported_payload_hash: str,
        command_id: str,
    ) -> dict[str, Any]:
        task_id = _safe_task_id(body.get("task_id"))
        path = self.inbox_dir / f"{task_id}.json"
        if path.exists():
            previous = _read_json(path)
            ack = dict(previous.get("ack") or {})
            ack["command_id"] = command_id
            ack["payload_hash"] = reported_payload_hash
            return ack

        ack = {
            "command_id": command_id,
            "task_id": task_id,
            "robot_id": str(body.get("robot_id") or ""),
            "accepted": True,
            "status": "stored",
            "reason": "",
            "payload_hash": reported_payload_hash,
            "received_at": utc_now(),
            "receiver_id": RECEIVER_ID,
        }
        _atomic_write(path, {
            "received_payload": deepcopy(body),
            "payload": deepcopy(body),
            "ack": ack,
        })
        return ack

    def load_task(self, task_id: str) -> dict[str, Any]:
        path = self.inbox_dir / f"{_safe_task_id(task_id)}.json"
        if not path.exists():
            raise FileNotFoundError(f"Task {task_id} is not stored")
        return _read_json(path)

    def load_execution(self, task_id: str) -> dict[str, Any] | None:
        path = self.execution_dir / f"{_safe_task_id(task_id)}.json"
        return _read_json(path) if path.exists() else None

    def write_execution(self, task_id: str, state: dict[str, Any]) -> dict[str, Any]:
        path = self.execution_dir / f"{_safe_task_id(task_id)}.json"
        record = dict(state)
        record["task_id"] = task_id
        record["updated_at"] = utc_now()
        _atomic_write(path, record)
        return record

    def interrupt_incomplete(self) -> list[dict[str, Any]]:
        interrupted: list[dict[str, Any]] = []
        for path in sorted(self.execution_dir.glob("*.json")):
            try:
                state = _read_json(path)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if state.get("state") not in {"QUEUED", "STARTING", "RUNNING", "CANCEL_REQUESTED"}:
                continue
            state["state"] = "INTERRUPTED"
            state["outcome"] = "INTERRUPTED"
            state["reason"] = "executor restarted before navigation completed"
            state["completed_at"] = utc_now()
            _atomic_write(path, state)
            interrupted.append(state)
        return interrupted

    def write_robot_status(self, value: dict[str, Any]) -> None:
        _atomic_write(self.data_dir / "robot_status.json", value)

    def write_execution_start(
        self,
        task_id: str,
        *,
        payload: dict[str, Any],
        start: dict[str, Any],
    ) -> dict[str, Any]:
        """Persist the robot-resolved start used for Nav2 execution."""
        path = self.inbox_dir / f"{_safe_task_id(task_id)}.json"
        if not path.exists():
            raise FileNotFoundError(f"Task {task_id} is not stored")
        record = _read_json(path)
        if "received_payload" not in record:
            record["received_payload"] = deepcopy(record.get("payload") or {})
        record["payload"] = deepcopy(payload)
        record["resolved_start"] = deepcopy(start)
        record["start_resolved_at"] = str(start.get("resolved_at") or utc_now())
        _atomic_write(path, record)
        return record


def _safe_task_id(value: Any) -> str:
    task_id = str(value or "")
    if not task_id or not _SAFE_ID.fullmatch(task_id):
        raise ValueError("task_id may contain only letters, digits, dot, underscore, colon, and hyphen")
    return task_id


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _atomic_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


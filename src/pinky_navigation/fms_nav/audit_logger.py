from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class AuditLogger:
    """Append structured events as one JSON object per line."""

    def __init__(self, path: Path, *, node_name: str, robot_id: str, domain_id: int) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.node_name = node_name
        self.robot_id = robot_id
        self.domain_id = domain_id

    def write(
        self,
        event: str,
        *,
        direction: str = "internal",
        topic: str = "",
        message_type: str = "",
        data: dict[str, Any] | None = None,
    ) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "direction": direction,
            "node": self.node_name,
            "robot_id": self.robot_id,
            "ros_domain_id": self.domain_id,
            "topic": topic,
            "message_type": message_type,
            "data": data or {},
        }
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


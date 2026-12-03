"""Play a non-blocking Pinky buzzer pattern for person alerts."""

from __future__ import annotations

import threading
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Empty


class BuzzerAlert(Node):
    """Wrap ``pinkylib.Buzzer`` behind a ROS event topic."""

    def __init__(self) -> None:
        """Initialize the hardware once and subscribe for alert events."""
        super().__init__('pinky_buzzer_alert')
        self.declare_parameter(
            'alert_topic', '/semantic_navigation/person_alert'
        )
        self.declare_parameter('buzzer_value', 3)
        self.declare_parameter('on_seconds', [0.12, 0.12, 0.22])
        self.declare_parameter('off_seconds', [0.08, 0.08])

        try:
            from pinkylib import Buzzer
        except ImportError as exc:
            raise RuntimeError(
                'buzzer_alert requires pinkylib on the physical robot'
            ) from exc

        self._buzzer = Buzzer()
        self._lock = threading.Lock()
        self._playing = False
        self._closing = False
        self._worker: threading.Thread | None = None
        self.create_subscription(
            Empty,
            str(self.get_parameter('alert_topic').value),
            self._on_alert,
            10,
        )
        self.get_logger().info('Pinky person-alert buzzer is ready')

    def _on_alert(self, _message: Empty) -> None:
        with self._lock:
            if self._playing or self._closing:
                return
            self._playing = True
        self._worker = threading.Thread(target=self._play_pattern, daemon=True)
        self._worker.start()

    def _play_pattern(self) -> None:
        on_seconds = [
            float(value) for value in self.get_parameter('on_seconds').value
        ]
        off_seconds = [
            float(value) for value in self.get_parameter('off_seconds').value
        ]
        buzzer_value = int(self.get_parameter('buzzer_value').value)
        try:
            for index, duration in enumerate(on_seconds):
                if self._closing:
                    break
                self._buzzer.buzzer_start()
                self._buzzer.buzzer(buzzer_value)
                time.sleep(max(0.0, duration))
                self._buzzer.buzzer_stop()
                if index < len(off_seconds):
                    time.sleep(max(0.0, off_seconds[index]))
        except Exception as exc:  # noqa: B902 - hardware errors stay isolated
            self.get_logger().error(f'buzzer pattern failed: {exc}')
        finally:
            try:
                self._buzzer.buzzer_stop()
            except Exception:  # noqa: B902 - best-effort hardware shutdown
                pass
            with self._lock:
                self._playing = False

    def destroy_node(self):
        """Stop and close the buzzer before destroying the node."""
        self._closing = True
        if self._worker is not None:
            self._worker.join(timeout=1.0)
        try:
            self._buzzer.buzzer_stop()
            self._buzzer.close()
        finally:
            return super().destroy_node()


def main(args=None) -> None:
    """Run the buzzer alert node."""
    rclpy.init(args=args)
    node = BuzzerAlert()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

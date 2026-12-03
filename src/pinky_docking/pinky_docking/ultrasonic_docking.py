"""ArUco-gated straight reverse docking with an ultrasonic stop threshold."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math


class UltrasonicDockingState(str, Enum):
    IDLE = "IDLE"
    WAIT_ULTRASONIC = "WAIT_ULTRASONIC"
    WAIT_MARKER = "WAIT_MARKER"
    REVERSE = "REVERSE"
    DOCKED = "DOCKED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class UltrasonicDockingConfig:
    marker_id: int = 1
    ultrasonic_target_m: float = 0.875
    ultrasonic_required_samples: int = 3
    ultrasonic_timeout: float = 0.50
    marker_timeout: float = 0.50
    docking_timeout: float = 120.0
    reverse_speed_mps: float = 0.008
    min_pose_quality: float = 0.15
    max_reprojection_error_px: float = 3.0

    def validate(self) -> None:
        positive = (
            self.ultrasonic_target_m,
            self.ultrasonic_timeout,
            self.marker_timeout,
            self.docking_timeout,
            self.reverse_speed_mps,
            self.max_reprojection_error_px,
        )
        if any(value <= 0.0 for value in positive):
            raise ValueError("초음파 도킹 거리, 속도, 시간 및 허용값은 0보다 커야 합니다.")
        if self.ultrasonic_required_samples <= 0:
            raise ValueError("ultrasonic_required_samples는 0보다 커야 합니다.")
        if self.marker_id < 0:
            raise ValueError("marker_id는 0 이상이어야 합니다.")
        if not 0.0 <= self.min_pose_quality <= 1.0:
            raise ValueError("min_pose_quality는 0과 1 사이여야 합니다.")


@dataclass(frozen=True)
class UltrasonicDockingObservation:
    ultrasonic_m: float | None
    ultrasonic_age: float
    marker_detected: bool
    marker_age: float
    marker_center_x_px: float
    center_error_x_px: float
    pose_quality: float
    reprojection_error_px: float


@dataclass(frozen=True)
class UltrasonicDockingCommand:
    state: UltrasonicDockingState
    linear_x: float
    angular_z: float
    left_wheel_mps: float
    right_wheel_mps: float
    lateral_error_m: float
    bearing_rad: float
    distance_scale: float
    wheel_travel_m: float
    pulse_duration_s: float
    reason: str


class UltrasonicDockingController:
    """Latch the configured marker and reverse to the ultrasonic target."""

    def __init__(self, config: UltrasonicDockingConfig | None = None) -> None:
        self.config = config or UltrasonicDockingConfig()
        self.config.validate()
        self.state = UltrasonicDockingState.IDLE
        self._started_at: float | None = None
        self._marker_acquired = False
        self._target_sample_count = 0

    def start(self, now: float) -> UltrasonicDockingCommand:
        self._started_at = now
        self._marker_acquired = False
        self._target_sample_count = 0
        self.state = UltrasonicDockingState.WAIT_ULTRASONIC
        return self._stop(self.state, "초음파와 ArUco 측정을 기다립니다.")

    def cancel(self) -> UltrasonicDockingCommand:
        self._started_at = None
        self._marker_acquired = False
        self.state = UltrasonicDockingState.IDLE
        return self._stop(self.state, "도킹이 취소되었습니다.")

    def update(
        self, observation: UltrasonicDockingObservation, now: float
    ) -> UltrasonicDockingCommand:
        if self.state in (
            UltrasonicDockingState.IDLE,
            UltrasonicDockingState.DOCKED,
            UltrasonicDockingState.FAILED,
        ):
            return self._stop(self.state, "도킹 제어가 정지 상태입니다.")

        if self._started_at is None or now - self._started_at > self.config.docking_timeout:
            self.state = UltrasonicDockingState.FAILED
            return self._stop(self.state, "초음파 도킹 제한 시간을 초과했습니다.")

        distance = observation.ultrasonic_m
        ultrasonic_valid = (
            distance is not None
            and math.isfinite(distance)
            and distance > 0.0
            and observation.ultrasonic_age <= self.config.ultrasonic_timeout
        )
        if not ultrasonic_valid:
            self.state = UltrasonicDockingState.WAIT_ULTRASONIC
            return self._stop(self.state, "유효한 초음파 거리값을 기다립니다.")

        marker_valid = (
            observation.marker_detected
            and observation.marker_age <= self.config.marker_timeout
            and observation.pose_quality >= self.config.min_pose_quality
            and observation.reprojection_error_px
            <= self.config.max_reprojection_error_px
        )
        if not self._marker_acquired and not marker_valid:
            self.state = UltrasonicDockingState.WAIT_MARKER
            return self._stop(
                self.state,
                f"ArUco ID {self.config.marker_id} 최초 인식을 기다립니다.",
            )
        if marker_valid:
            self._marker_acquired = True

        if self._target_reached(distance):
            self.state = UltrasonicDockingState.DOCKED
            return self._stop(
                self.state,
                f"초음파 거리 {distance:.3f} m가 "
                f"임계값 {self.config.ultrasonic_target_m:.3f} m 이상; 도킹 종료",
            )

        self.state = UltrasonicDockingState.REVERSE
        speed = self.config.reverse_speed_mps
        return UltrasonicDockingCommand(
            self.state,
            -speed,
            0.0,
            -speed,
            -speed,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            "ArUco 확인 완료; 초음파 임계값까지 직선 후진",
        )

    def _target_reached(self, distance: float) -> bool:
        over_threshold = distance >= self.config.ultrasonic_target_m
        self._target_sample_count = (
            self._target_sample_count + 1 if over_threshold else 0
        )
        return self._target_sample_count >= self.config.ultrasonic_required_samples

    @staticmethod
    def _stop(
        state: UltrasonicDockingState, reason: str
    ) -> UltrasonicDockingCommand:
        return UltrasonicDockingCommand(
            state,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            reason,
        )

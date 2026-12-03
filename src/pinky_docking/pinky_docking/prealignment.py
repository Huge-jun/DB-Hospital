"""ArUco-referenced, odometry-stabilized heading alignment before docking."""

from __future__ import annotations

from dataclasses import dataclass
import math


def normalize_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


@dataclass(frozen=True)
class PreAlignmentResult:
    angular_z: float
    complete: bool
    marker_error: float
    odom_error: float
    reason: str


class MarkerOdomPreAligner:
    """Track the saved ArUco heading while using odometry for stability."""

    def __init__(
        self,
        *,
        tolerance_deg: float = 6.0,
        settled_rate_deg_s: float = 2.0,
        settle_time: float = 0.5,
        target_alpha: float = 0.25,
        angular_gain: float = 1.2,
        angular_damping: float = 0.15,
        angular_speed_min: float = 0.04,
        angular_speed_max: float = 0.12,
    ) -> None:
        positive = (
            tolerance_deg,
            settled_rate_deg_s,
            settle_time,
            angular_gain,
            angular_speed_min,
            angular_speed_max,
        )
        if any(value <= 0.0 for value in positive):
            raise ValueError("사전 방향 정렬 허용값과 속도는 0보다 커야 합니다.")
        if not 0.0 < target_alpha <= 1.0:
            raise ValueError("prealign target_alpha는 0보다 크고 1 이하여야 합니다.")
        if angular_damping < 0.0:
            raise ValueError("prealign angular_damping은 0 이상이어야 합니다.")
        if angular_speed_min > angular_speed_max:
            raise ValueError("prealign 최소 각속도는 최대 각속도보다 클 수 없습니다.")

        self.tolerance = math.radians(tolerance_deg)
        self.settled_rate = math.radians(settled_rate_deg_s)
        self.settle_time = settle_time
        self.target_alpha = target_alpha
        self.angular_gain = angular_gain
        self.angular_damping = angular_damping
        self.angular_speed_min = angular_speed_min
        self.angular_speed_max = angular_speed_max
        self.target_odom_yaw: float | None = None
        self._settled_since: float | None = None
        self.complete = False

    def reset(self) -> None:
        self.target_odom_yaw = None
        self._settled_since = None
        self.complete = False

    def update(
        self,
        now: float,
        marker_yaw_error: float,
        odom_yaw: float,
        odom_yaw_rate: float,
    ) -> PreAlignmentResult:
        if self.complete:
            return PreAlignmentResult(
                0.0, True, marker_yaw_error, 0.0, "사전 방향 정렬 완료"
            )

        candidate_target = normalize_angle(odom_yaw + marker_yaw_error)
        if self.target_odom_yaw is None:
            self.target_odom_yaw = candidate_target
        else:
            correction = normalize_angle(candidate_target - self.target_odom_yaw)
            self.target_odom_yaw = normalize_angle(
                self.target_odom_yaw + self.target_alpha * correction
            )

        odom_error = normalize_angle(self.target_odom_yaw - odom_yaw)
        within_heading = (
            abs(marker_yaw_error) <= self.tolerance
            and abs(odom_error) <= self.tolerance
        )
        settled = abs(odom_yaw_rate) <= self.settled_rate
        if within_heading and settled:
            if self._settled_since is None:
                self._settled_since = now
            if now - self._settled_since >= self.settle_time:
                self.complete = True
                return PreAlignmentResult(
                    0.0,
                    True,
                    marker_yaw_error,
                    odom_error,
                    "사전 방향 정렬 완료",
                )
            return PreAlignmentResult(
                0.0,
                False,
                marker_yaw_error,
                odom_error,
                "방향 정렬 후 정지 상태를 확인 중입니다.",
            )

        self._settled_since = None
        angular = (
            self.angular_gain * odom_error
            - self.angular_damping * odom_yaw_rate
        )
        angular = clamp(
            angular, -self.angular_speed_max, self.angular_speed_max
        )
        if abs(angular) < self.angular_speed_min:
            direction_error = (
                odom_error if abs(odom_error) > 1e-9 else marker_yaw_error
            )
            angular = math.copysign(self.angular_speed_min, direction_error)
        return PreAlignmentResult(
            angular,
            False,
            marker_yaw_error,
            odom_error,
            "ArUco 마커와 odometry를 이용해 도킹 방향을 정렬 중입니다.",
        )

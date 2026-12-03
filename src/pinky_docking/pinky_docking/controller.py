"""SE(2) visual-docking state estimator and differential-drive controller."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from .pose_math import (
    normalize_angle,
    relative_pose_from_world_goal,
    world_goal_from_relative_pose,
)


class DockingState(str, Enum):
    IDLE = "IDLE"
    SEARCH_MARKER = "SEARCH_MARKER"
    RECOVER_MARKER = "RECOVER_MARKER"
    ALIGN = "ALIGN"
    POSE_CORRECTION = "POSE_CORRECTION"
    FORWARD_APPROACH = "FORWARD_APPROACH"
    FINAL_APPROACH = "FINAL_APPROACH"
    REVERSE_RECOVERY = "REVERSE_RECOVERY"
    WAIT_IR_SENSOR = "WAIT_IR_SENSOR"
    INFRARED_APPROACH = "INFRARED_APPROACH"
    ALIGNED = "ALIGNED"
    DOCKED = "DOCKED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class DockingMeasurement:
    """Visual target pose plus the synchronized robot odometry state."""

    detected: bool
    goal_pose_valid: bool = False
    goal_x: float = 0.0
    goal_y: float = 0.0
    goal_yaw_rad: float = 0.0
    marker_bearing_rad: float = 0.0
    marker_base_x: float = 0.0
    marker_base_y: float = 0.0
    marker_edge_margin_ratio: float = 1.0
    pose_quality: float = 0.0
    reprojection_error_px: float = math.inf
    measurement_age: float = 0.0
    odom_x: float | None = None
    odom_y: float | None = None
    odom_yaw_rad: float | None = None
    odom_age: float = math.inf
    # Legacy fields retained for the non-ROS command-line monitor.
    error_x: float = 0.0
    error_z: float = 0.0
    error_yaw_deg: float = 0.0
    center_error_x_px: float = 0.0
    robot_yaw_rad: float | None = None


@dataclass(frozen=True)
class VelocityCommand:
    state: DockingState
    calculated_linear_x: float
    calculated_angular_z: float
    linear_x: float
    angular_z: float
    motion_enabled: bool
    reason: str


@dataclass
class DockingConfig:
    # Goal tolerances: old z means longitudinal, old x means lateral.
    x_tolerance: float = 0.005
    z_tolerance: float = 0.015
    yaw_tolerance_deg: float = 3.0
    aligned_x_exit_tolerance: float = 0.008
    aligned_z_exit_tolerance: float = 0.025
    aligned_yaw_exit_tolerance_deg: float = 5.0
    final_approach_distance: float = 0.150
    marker_lost_timeout: float = 0.25
    odom_timeout: float = 0.50
    odom_only_timeout: float = 1.00
    docking_timeout: float = 120.0
    approach_speed_max: float = 0.060
    approach_speed_min: float = 0.012
    final_speed: float = 0.012
    infrared_entry_tolerance: float = 0.010
    infrared_approach_speed: float = 0.008
    infrared_approach_timeout: float = 10.0
    odom_only_speed_max: float = 0.015
    angular_speed_min: float = 0.04
    angular_speed_max: float = 0.15
    distance_gain: float = 0.30
    path_heading_gain: float = 1.20
    goal_heading_gain: float = 0.35
    final_heading_gain: float = 0.80
    max_drive_heading_deg: float = 35.0
    target_filter_alpha: float = 0.35
    max_goal_jump_m: float = 0.25
    max_goal_jump_deg: float = 25.0
    min_pose_quality: float = 0.15
    max_reprojection_error_px: float = 3.0
    visibility_soft_limit_deg: float = 18.0
    visibility_hard_limit_deg: float = 25.0
    visibility_edge_margin_ratio: float = 0.08
    visibility_gain: float = 0.80
    longitudinal_priority_lateral_m: float = 0.080
    longitudinal_priority_bearing_deg: float = 12.0
    longitudinal_center_deadband_deg: float = 6.0
    longitudinal_steering_max: float = 0.08
    recovery_bearing_tolerance_deg: float = 6.0
    recovery_angular_speed_min: float = 0.04
    recovery_angular_speed_max: float = 0.12
    recovery_bearing_gain: float = 1.2
    recovery_sweep_period: float = 3.0
    recovery_sweep_ratio: float = 0.55
    rotation_stall_timeout: float = 3.0
    rotation_progress_min_deg: float = 0.5
    # Deprecated total-rotation limits. Kept for old parameter files only;
    # legitimate pose correction is no longer stopped by elapsed angle/time.
    max_continuous_rotation_time: float = 6.0
    max_continuous_rotation_angle_deg: float = 25.0
    motion_enabled: bool = False

    # Deprecated names accepted by older launch/config code.
    bearing_gain: float = 0.8
    heading_gain: float = 0.5
    lateral_correction_speed: float = 0.012
    lateral_correction_exit_tolerance: float = 0.0005
    lateral_correction_lookahead: float = 0.20
    lateral_correction_angle_min_deg: float = 2.0
    lateral_correction_angle_max_deg: float = 10.0
    heading_alignment_tolerance_deg: float = 0.5
    longitudinal_lateral_gain: float = 2.0


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def normalize_radians(angle: float) -> float:
    """Compatibility name for the previous controller API."""
    return normalize_angle(angle)


class DockingController:
    """Fuse visual SE(2) goals with odometry and control a differential drive."""

    def __init__(self, config: DockingConfig | None = None):
        self.config = config or DockingConfig()
        self.state = DockingState.IDLE
        self._started_at: float | None = None
        self._goal_odom: tuple[float, float, float] | None = None
        self._marker_odom: tuple[float, float] | None = None
        self._reference_marker_base: tuple[float, float] | None = None
        self._last_visual_at: float | None = None
        self._recovery_started_at: float | None = None
        self._rotation_started_at: float | None = None
        self._rotation_direction = 0
        self._rotation_progress_yaw: float | None = None
        self._rotation_progress_at: float | None = None
        self._terminal_reason: str | None = None
        self._infrared_approach_started_at: float | None = None
        self.last_relative_goal: tuple[float, float, float] | None = None

    def start(self, now: float) -> VelocityCommand:
        self._started_at = now
        self._goal_odom = None
        self._marker_odom = None
        self._reference_marker_base = None
        self._last_visual_at = None
        self._recovery_started_at = None
        self._terminal_reason = None
        self._infrared_approach_started_at = None
        self.last_relative_goal = None
        self._reset_rotation_watchdog()
        self.state = DockingState.SEARCH_MARKER
        return self._stop("도킹 시작: 유효한 마커 자세와 odometry를 기다립니다.")

    def cancel(self) -> VelocityCommand:
        self._started_at = None
        self._goal_odom = None
        self._marker_odom = None
        self._reference_marker_base = None
        self._last_visual_at = None
        self._recovery_started_at = None
        self._terminal_reason = None
        self._infrared_approach_started_at = None
        self.last_relative_goal = None
        self._reset_rotation_watchdog()
        self.state = DockingState.IDLE
        return self._stop("도킹 작업이 취소되었습니다.")

    def update(
        self,
        measurement: DockingMeasurement,
        now: float,
        dock_success: bool = False,
        dock_sensor_ready: bool = False,
    ) -> VelocityCommand:
        if self._started_at is None:
            return self._set_state(
                DockingState.IDLE,
                0.0,
                0.0,
                "Nav2 도착 후 자동 도킹 시작을 기다리는 중입니다.",
            )
        if self.state in (DockingState.DOCKED, DockingState.FAILED):
            return self._stop(
                self._terminal_reason
                or "도킹 종료 상태입니다. 새 시작 요청이 필요합니다."
            )
        if self.state == DockingState.INFRARED_APPROACH and dock_success:
            self.state = DockingState.DOCKED
            self._terminal_reason = "도킹 종료"
            return self._stop(self._terminal_reason)
        if now - self._started_at > self.config.docking_timeout:
            return self._fail("도킹 제한 시간을 초과했습니다.")

        odom_yaw = (
            measurement.odom_yaw_rad
            if measurement.odom_yaw_rad is not None
            else measurement.robot_yaw_rad
        )
        if (
            measurement.odom_x is None
            or measurement.odom_y is None
            or odom_yaw is None
            or measurement.odom_age > self.config.odom_timeout
        ):
            self._reset_rotation_watchdog()
            self.state = DockingState.SEARCH_MARKER
            return self._stop("안전 정지: 최신 odometry 자세가 없습니다.")

        if self.state == DockingState.INFRARED_APPROACH:
            if (
                self._infrared_approach_started_at is not None
                and now - self._infrared_approach_started_at
                > self.config.infrared_approach_timeout
            ):
                return self._fail("최종 후진 제한 시간을 초과했습니다.")
            if not dock_sensor_ready:
                return self._stop("안전 정지: 최신 적외선 센서 값이 없습니다.")
            return self._set_state(
                DockingState.INFRARED_APPROACH,
                -self.config.infrared_approach_speed,
                0.0,
                "최종 저속 후진 중입니다.",
            )

        visual_valid = self._visual_is_valid(measurement)
        if visual_valid:
            visual_valid = self._update_world_goal(measurement, odom_yaw)
            if visual_valid:
                self._update_world_marker(measurement, odom_yaw)
                self._update_reference_marker(measurement)
                self._last_visual_at = now
                self._recovery_started_at = None

        if self._goal_odom is None:
            self.state = DockingState.SEARCH_MARKER
            return self._stop("완전한 ArUco 자세로 도킹 목표를 초기화하는 중입니다.")

        visual_age = (
            math.inf if self._last_visual_at is None else now - self._last_visual_at
        )

        relative_goal = relative_pose_from_world_goal(
            measurement.odom_x,
            measurement.odom_y,
            odom_yaw,
            *self._goal_odom,
        )
        self.last_relative_goal = relative_goal
        predicted_marker = self._predicted_marker_pose(
            measurement.odom_x, measurement.odom_y, odom_yaw
        )
        if not visual_valid and predicted_marker is None:
            self.state = DockingState.SEARCH_MARKER
            return self._stop("마커의 odom 위치가 없어 능동 재탐색을 시작할 수 없습니다.")
        if not visual_valid and visual_age > self.config.odom_only_timeout:
            return self._marker_recovery_command(now, visual_age, predicted_marker)

        reference_error = self._reference_translation_error(
            measurement, visual_valid, predicted_marker
        )
        if reference_error is not None:
            longitudinal_command = self._longitudinal_priority_command(
                reference_error[0],
                reference_error[1],
                reference_error[2],
                now,
                dock_sensor_ready,
            )
            if longitudinal_command is not None:
                return self._guard_rotation(longitudinal_command, now, odom_yaw)

        if self.state == DockingState.ALIGNED and self._within_exit(relative_goal):
            return self._stop("도킹 목표 자세의 유지 허용 범위 안입니다.")
        if self._within_target(relative_goal):
            self._reset_rotation_watchdog()
            self.state = DockingState.ALIGNED
            return self._stop("로봇, 목표점, 마커의 통합 자세 오차가 허용 범위입니다.")

        linear, angular = self._pose_command(relative_goal)
        if visual_valid:
            linear, angular = self._preserve_visibility(
                linear,
                angular,
                measurement.marker_bearing_rad,
                measurement.marker_edge_margin_ratio,
            )
        else:
            linear = clamp(
                linear,
                -self.config.odom_only_speed_max,
                self.config.odom_only_speed_max,
            )
            linear, angular = self._preserve_visibility(
                linear, angular, predicted_marker[2], 1.0
            )
        angular = self._actionable_angular_speed(angular)

        distance = math.hypot(relative_goal[0], relative_goal[1])
        if abs(linear) <= 1e-9:
            state = DockingState.ALIGN
        elif linear < 0.0:
            state = DockingState.REVERSE_RECOVERY
        elif distance <= self.config.final_approach_distance:
            state = DockingState.FINAL_APPROACH
        else:
            state = DockingState.FORWARD_APPROACH
        source = "ArUco+odom" if visual_valid else "짧은 ArUco 유실: odom 보간"
        command = self._set_state(
            state,
            linear,
            angular,
            f"{source} 기반 목표 자세 추종: "
            f"x={relative_goal[0]:+.3f}, y={relative_goal[1]:+.3f}, "
            f"yaw={math.degrees(relative_goal[2]):+.1f}deg",
        )
        return self._guard_rotation(command, now, odom_yaw)

    def _visual_is_valid(self, measurement: DockingMeasurement) -> bool:
        return (
            measurement.detected
            and measurement.goal_pose_valid
            and measurement.measurement_age <= self.config.marker_lost_timeout
            and measurement.pose_quality >= self.config.min_pose_quality
            and measurement.reprojection_error_px
            <= self.config.max_reprojection_error_px
        )

    def _update_world_goal(
        self, measurement: DockingMeasurement, odom_yaw: float
    ) -> bool:
        candidate = world_goal_from_relative_pose(
            measurement.odom_x,
            measurement.odom_y,
            odom_yaw,
            measurement.goal_x,
            measurement.goal_y,
            measurement.goal_yaw_rad,
        )
        if self._goal_odom is None:
            self._goal_odom = candidate
            return True

        jump = math.hypot(
            candidate[0] - self._goal_odom[0],
            candidate[1] - self._goal_odom[1],
        )
        yaw_jump = abs(normalize_angle(candidate[2] - self._goal_odom[2]))
        if (
            jump > self.config.max_goal_jump_m
            or math.degrees(yaw_jump) > self.config.max_goal_jump_deg
        ):
            return False

        alpha = self.config.target_filter_alpha
        self._goal_odom = (
            self._goal_odom[0] + alpha * (candidate[0] - self._goal_odom[0]),
            self._goal_odom[1] + alpha * (candidate[1] - self._goal_odom[1]),
            normalize_angle(
                self._goal_odom[2]
                + alpha * normalize_angle(candidate[2] - self._goal_odom[2])
            ),
        )
        return True

    def _update_world_marker(
        self, measurement: DockingMeasurement, odom_yaw: float
    ) -> None:
        marker = world_goal_from_relative_pose(
            measurement.odom_x,
            measurement.odom_y,
            odom_yaw,
            measurement.marker_base_x,
            measurement.marker_base_y,
            0.0,
        )
        candidate = (marker[0], marker[1])
        if self._marker_odom is None:
            self._marker_odom = candidate
            return
        alpha = self.config.target_filter_alpha
        self._marker_odom = (
            self._marker_odom[0] + alpha * (candidate[0] - self._marker_odom[0]),
            self._marker_odom[1] + alpha * (candidate[1] - self._marker_odom[1]),
        )

    def _update_reference_marker(self, measurement: DockingMeasurement) -> None:
        """Recover the saved marker translation from the published errors."""
        candidate = (
            measurement.marker_base_x - measurement.error_z,
            measurement.marker_base_y - measurement.error_x,
        )
        if self._reference_marker_base is None:
            self._reference_marker_base = candidate
            return
        alpha = self.config.target_filter_alpha
        self._reference_marker_base = (
            self._reference_marker_base[0]
            + alpha * (candidate[0] - self._reference_marker_base[0]),
            self._reference_marker_base[1]
            + alpha * (candidate[1] - self._reference_marker_base[1]),
        )

    def _reference_translation_error(
        self,
        measurement: DockingMeasurement,
        visual_valid: bool,
        predicted_marker: tuple[float, float, float] | None,
    ) -> tuple[float, float, float] | None:
        if visual_valid:
            return (
                measurement.error_z,
                measurement.error_x,
                measurement.marker_bearing_rad,
            )
        if predicted_marker is None or self._reference_marker_base is None:
            return None
        return (
            predicted_marker[0] - self._reference_marker_base[0],
            predicted_marker[1] - self._reference_marker_base[1],
            predicted_marker[2],
        )

    def _longitudinal_priority_command(
        self,
        forward_error: float,
        lateral_error: float,
        marker_bearing: float,
        now: float,
        dock_sensor_ready: bool,
    ) -> VelocityCommand | None:
        """Prefer straight distance correction inside a safe lateral corridor."""
        if abs(lateral_error) > self.config.longitudinal_priority_lateral_m:
            return None

        bearing_limit = math.radians(
            self.config.longitudinal_priority_bearing_deg
        )
        center_deadband = math.radians(
            self.config.longitudinal_center_deadband_deg
        )
        if abs(marker_bearing) > bearing_limit:
            angular = clamp(
                self.config.recovery_bearing_gain * marker_bearing,
                -self.config.longitudinal_steering_max,
                self.config.longitudinal_steering_max,
            )
            angular = self._actionable_angular_speed(angular)
            return self._set_state(
                DockingState.ALIGN,
                0.0,
                angular,
                "전후 접근 전 마커를 정면 범위로 복귀: "
                f"forward={forward_error:+.3f}, lateral={lateral_error:+.3f}, "
                f"bearing={math.degrees(marker_bearing):+.1f}deg",
            )

        if abs(forward_error) <= self.config.infrared_entry_tolerance:
            self._reset_rotation_watchdog()
            if not dock_sensor_ready:
                self.state = DockingState.WAIT_IR_SENSOR
                return self._stop(
                    "전후 오차 10 mm 이내; 적외선 센서 준비를 기다립니다: "
                    f"forward={forward_error:+.3f}"
                )
            self.state = DockingState.INFRARED_APPROACH
            self._infrared_approach_started_at = now
            return self._set_state(
                DockingState.INFRARED_APPROACH,
                -self.config.infrared_approach_speed,
                0.0,
                "전후 오차 10 mm 이내; 최종 저속 후진을 시작합니다: "
                f"forward={forward_error:+.3f}",
            )

        maximum = (
            self.config.final_speed
            if abs(forward_error) <= self.config.final_approach_distance
            else self.config.approach_speed_max
        )
        speed = clamp(
            self.config.distance_gain * abs(forward_error),
            self.config.approach_speed_min,
            maximum,
        )
        linear = math.copysign(speed, forward_error)
        angular = 0.0
        if abs(marker_bearing) > center_deadband:
            angular = clamp(
                self.config.recovery_bearing_gain * marker_bearing,
                -self.config.longitudinal_steering_max,
                self.config.longitudinal_steering_max,
            )
            angular = self._actionable_angular_speed(angular)
            linear *= 0.75
        if linear < 0.0:
            state = DockingState.REVERSE_RECOVERY
        elif abs(forward_error) <= self.config.final_approach_distance:
            state = DockingState.FINAL_APPROACH
        else:
            state = DockingState.FORWARD_APPROACH
        return self._set_state(
            state,
            linear,
            angular,
            "좌우 안전 범위에서 전후 거리 우선 추종: "
            f"forward={forward_error:+.3f}, lateral={lateral_error:+.3f}, "
            f"bearing={math.degrees(marker_bearing):+.1f}deg",
        )

    def _predicted_marker_pose(
        self, robot_x: float, robot_y: float, robot_yaw: float
    ) -> tuple[float, float, float] | None:
        if self._marker_odom is None:
            return None
        marker_x, marker_y, _ = relative_pose_from_world_goal(
            robot_x,
            robot_y,
            robot_yaw,
            self._marker_odom[0],
            self._marker_odom[1],
            robot_yaw,
        )
        return marker_x, marker_y, math.atan2(marker_y, marker_x)

    def _marker_recovery_command(
        self,
        now: float,
        visual_age: float,
        predicted_marker: tuple[float, float, float],
    ) -> VelocityCommand:
        """Actively reacquire the marker around its odometry-predicted bearing."""
        if self._recovery_started_at is None:
            self._recovery_started_at = now
            self._reset_rotation_watchdog()
        bearing = predicted_marker[2]
        tolerance = math.radians(self.config.recovery_bearing_tolerance_deg)
        if abs(bearing) > tolerance:
            angular = clamp(
                self.config.recovery_bearing_gain * bearing,
                -self.config.recovery_angular_speed_max,
                self.config.recovery_angular_speed_max,
            )
            if abs(angular) < self.config.recovery_angular_speed_min:
                angular = math.copysign(
                    self.config.recovery_angular_speed_min, bearing
                )
            action = "예측된 마커 방위로 회전"
        else:
            phase = (
                2.0
                * math.pi
                * (now - self._recovery_started_at)
                / self.config.recovery_sweep_period
            )
            angular = (
                self.config.recovery_angular_speed_max
                * self.config.recovery_sweep_ratio
                * math.cos(phase)
            )
            action = "예측 방위 주변을 좌우 탐색"
        return self._set_state(
            DockingState.RECOVER_MARKER,
            0.0,
            angular,
            f"{action}: visual_lost={visual_age:.1f}s, "
            f"predicted_bearing={math.degrees(bearing):+.1f}deg",
        )

    def _within_target(self, goal: tuple[float, float, float]) -> bool:
        return (
            abs(goal[0]) <= self.config.z_tolerance
            and abs(goal[1]) <= self.config.x_tolerance
            and abs(math.degrees(goal[2])) <= self.config.yaw_tolerance_deg
        )

    def _within_exit(self, goal: tuple[float, float, float]) -> bool:
        return (
            abs(goal[0]) <= self.config.aligned_z_exit_tolerance
            and abs(goal[1]) <= self.config.aligned_x_exit_tolerance
            and abs(math.degrees(goal[2]))
            <= self.config.aligned_yaw_exit_tolerance_deg
        )

    def _pose_command(
        self, goal: tuple[float, float, float]
    ) -> tuple[float, float]:
        """Polar pose controller using position bearing and terminal yaw."""
        forward, left, goal_yaw = goal
        distance = math.hypot(forward, left)
        if (
            abs(forward) <= self.config.z_tolerance
            and abs(left) <= self.config.x_tolerance
        ):
            return 0.0, clamp(
                self.config.final_heading_gain * goal_yaw,
                -self.config.angular_speed_max,
                self.config.angular_speed_max,
            )

        direction = 1.0 if forward >= 0.0 else -1.0
        virtual_forward = direction * forward
        virtual_left = direction * left
        path_heading = math.atan2(virtual_left, virtual_forward)
        terminal_heading = normalize_angle(goal_yaw - path_heading)
        angular = (
            self.config.path_heading_gain * path_heading
            + self.config.goal_heading_gain * terminal_heading
        )
        angular = clamp(
            angular, -self.config.angular_speed_max, self.config.angular_speed_max
        )

        if abs(math.degrees(path_heading)) > self.config.max_drive_heading_deg:
            return 0.0, angular
        maximum = (
            self.config.final_speed
            if distance <= self.config.final_approach_distance
            else self.config.approach_speed_max
        )
        speed = clamp(
            self.config.distance_gain * distance,
            self.config.approach_speed_min,
            maximum,
        )
        # Slow down as the required curvature grows; never infer steering from
        # the marker's image x coordinate.
        speed *= max(0.25, math.cos(path_heading))
        return direction * speed, angular

    def _preserve_visibility(
        self,
        linear: float,
        angular: float,
        marker_bearing: float,
        marker_edge_margin_ratio: float,
    ) -> tuple[float, float]:
        """Apply a camera-FOV safety constraint after coordinate control."""
        bearing = marker_bearing
        soft = math.radians(self.config.visibility_soft_limit_deg)
        hard = math.radians(self.config.visibility_hard_limit_deg)
        edge_pressure = clamp(
            (self.config.visibility_edge_margin_ratio
             - marker_edge_margin_ratio)
            / self.config.visibility_edge_margin_ratio,
            0.0,
            1.0,
        )
        angle_pressure = clamp((abs(bearing) - soft) / (hard - soft), 0.0, 1.0)
        pressure = max(edge_pressure, angle_pressure)
        if pressure <= 0.0:
            return linear, angular

        angular += pressure * self.config.visibility_gain * bearing
        angular = clamp(
            angular, -self.config.angular_speed_max, self.config.angular_speed_max
        )
        if abs(bearing) >= hard and angular * bearing < 0.0:
            angular = math.copysign(
                min(self.config.angular_speed_max, self.config.visibility_gain * abs(bearing)),
                bearing,
            )
        linear *= 1.0 - 0.75 * pressure
        return linear, angular

    def _actionable_angular_speed(self, angular: float) -> float:
        """Remove angular commands below the robot's measured drive deadband."""
        if abs(angular) <= 1e-9:
            return 0.0
        if abs(angular) < self.config.angular_speed_min:
            return math.copysign(self.config.angular_speed_min, angular)
        return angular

    def _guard_rotation(
        self,
        command: VelocityCommand,
        now: float,
        robot_yaw_rad: float,
    ) -> VelocityCommand:
        rotating_in_place = (
            abs(command.calculated_linear_x) < 1e-6
            and abs(command.calculated_angular_z)
            >= 0.8 * self.config.angular_speed_min
        )
        if not rotating_in_place:
            self._reset_rotation_watchdog()
            return command
        direction = 1 if command.calculated_angular_z > 0.0 else -1
        if self._rotation_started_at is None or direction != self._rotation_direction:
            self._rotation_started_at = now
            self._rotation_direction = direction
            self._rotation_progress_yaw = robot_yaw_rad
            self._rotation_progress_at = now
            return command

        progress = abs(
            math.degrees(normalize_angle(robot_yaw_rad - self._rotation_progress_yaw))
        )
        if progress >= self.config.rotation_progress_min_deg:
            self._rotation_progress_yaw = robot_yaw_rad
            self._rotation_progress_at = now
            return command
        if now - self._rotation_progress_at <= self.config.rotation_stall_timeout:
            return command
        return self._fail(
            "안전 정지: 회전 명령 중 odometry 각도가 변하지 않아 구동 stall로 판단했습니다."
        )

    def _reset_rotation_watchdog(self) -> None:
        self._rotation_started_at = None
        self._rotation_direction = 0
        self._rotation_progress_yaw = None
        self._rotation_progress_at = None

    def _stop(self, reason: str) -> VelocityCommand:
        return self._set_state(self.state, 0.0, 0.0, reason)

    def _fail(self, reason: str) -> VelocityCommand:
        self.state = DockingState.FAILED
        self._terminal_reason = reason
        self._reset_rotation_watchdog()
        return self._stop(reason)

    def _set_state(
        self,
        state: DockingState,
        calculated_linear_x: float,
        calculated_angular_z: float,
        reason: str,
    ) -> VelocityCommand:
        self.state = state
        enabled = self.config.motion_enabled
        return VelocityCommand(
            state=state,
            calculated_linear_x=calculated_linear_x,
            calculated_angular_z=calculated_angular_z,
            linear_x=calculated_linear_x if enabled else 0.0,
            angular_z=calculated_angular_z if enabled else 0.0,
            motion_enabled=enabled,
            reason=reason,
        )

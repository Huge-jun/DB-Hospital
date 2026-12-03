"""Rigid-transform helpers for camera-relative visual docking.

The notation ``T_a_b`` means a transform that maps coordinates in frame b to
frame a.  ArUco/solvePnP returns ``T_camera_marker``.
"""

from __future__ import annotations

import math

import numpy as np


def normalize_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def rodrigues_to_matrix(rotation_vector: np.ndarray) -> np.ndarray:
    """Convert an axis-angle vector to a 3x3 rotation matrix."""
    vector = np.asarray(rotation_vector, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(vector))
    if theta <= 1e-12:
        return np.eye(3, dtype=np.float64)
    axis = vector / theta
    x, y, z = axis
    skew = np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64
    )
    return (
        np.eye(3, dtype=np.float64)
        + math.sin(theta) * skew
        + (1.0 - math.cos(theta)) * (skew @ skew)
    )


def matrix_to_rodrigues(rotation: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to its shortest axis-angle vector."""
    matrix = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    cosine = max(-1.0, min(1.0, (float(np.trace(matrix)) - 1.0) / 2.0))
    theta = math.acos(cosine)
    if theta <= 1e-10:
        return np.zeros(3, dtype=np.float64)
    if abs(math.pi - theta) <= 1e-5:
        eigenvalues, eigenvectors = np.linalg.eig(matrix)
        index = int(np.argmin(np.abs(eigenvalues - 1.0)))
        axis = np.real(eigenvectors[:, index])
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        return axis * theta
    axis = np.array(
        [
            matrix[2, 1] - matrix[1, 2],
            matrix[0, 2] - matrix[2, 0],
            matrix[1, 0] - matrix[0, 1],
        ],
        dtype=np.float64,
    ) / (2.0 * math.sin(theta))
    return axis * theta


def transform_from_pose(rotation_vector: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Build a homogeneous transform from solvePnP output."""
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rodrigues_to_matrix(rotation_vector)
    transform[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return transform


def invert_transform(transform: np.ndarray) -> np.ndarray:
    """Invert a rigid homogeneous transform without a general matrix inverse."""
    value = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = value[:3, :3].T
    inverse[:3, 3] = -(inverse[:3, :3] @ value[:3, 3])
    return inverse


def mean_rotation_vectors(rotation_vectors: list[np.ndarray]) -> np.ndarray:
    """Average rotations on SO(3), avoiding the rvec +/-pi discontinuity."""
    if not rotation_vectors:
        raise ValueError("rotation_vectors must not be empty")
    matrix_sum = sum(
        (rodrigues_to_matrix(vector) for vector in rotation_vectors),
        np.zeros((3, 3), dtype=np.float64),
    )
    left, _, right = np.linalg.svd(matrix_sum)
    rotation = left @ right
    if np.linalg.det(rotation) < 0.0:
        left[:, -1] *= -1.0
        rotation = left @ right
    return matrix_to_rodrigues(rotation)


def default_base_from_optical(
    camera_forward_m: float = 0.0332,
    camera_left_m: float = 0.0,
    camera_height_m: float = 0.0354,
    camera_tilt_deg: float = 8.0,
    camera_roll_deg: float = 180.0,
) -> np.ndarray:
    """Return Pinky's nominal ``T_base_camera_optical`` transform.

    Optical axes are OpenCV/ROS optical convention (+x right, +y down,
    +z forward).  Positive camera tilt points the optical axis downward.
    The physical Pinky camera image axes are rolled 180 degrees relative to
    the nominal optical frame. This was verified from live command/bearing
    data and remains configurable in YAML.
    """
    tilt = math.radians(camera_tilt_deg)
    cosine = math.cos(tilt)
    sine = math.sin(tilt)
    transform = np.eye(4, dtype=np.float64)
    nominal_rotation = np.array(
        [
            [0.0, -sine, cosine],
            [-1.0, 0.0, 0.0],
            [0.0, -cosine, -sine],
        ],
        dtype=np.float64,
    )
    roll = math.radians(camera_roll_deg)
    roll_rotation = np.array(
        [
            [math.cos(roll), -math.sin(roll), 0.0],
            [math.sin(roll), math.cos(roll), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    transform[:3, :3] = nominal_rotation @ roll_rotation
    transform[:3, 3] = [camera_forward_m, camera_left_m, camera_height_m]
    return transform


def relative_goal_in_base(
    current_rvec: np.ndarray,
    current_tvec: np.ndarray,
    reference_rvec: np.ndarray,
    reference_tvec: np.ndarray,
    base_from_optical: np.ndarray,
) -> dict[str, float | np.ndarray]:
    """Resolve the saved docking pose in the robot's current base frame.

    ``T_Cnow_M * inv(T_Cgoal_M)`` is the desired camera frame expressed in
    the current camera frame.  Conjugating by the fixed camera extrinsic turns
    it into ``T_Bnow_Bgoal``.  This preserves marker translation *and* full
    orientation, unlike image-centre steering.
    """
    current_camera_from_marker = transform_from_pose(current_rvec, current_tvec)
    goal_camera_from_marker = transform_from_pose(reference_rvec, reference_tvec)
    current_camera_from_goal_camera = (
        current_camera_from_marker @ invert_transform(goal_camera_from_marker)
    )
    base_from_optical_value = np.asarray(base_from_optical, dtype=np.float64).reshape(
        4, 4
    )
    current_base_from_goal_base = (
        base_from_optical_value
        @ current_camera_from_goal_camera
        @ invert_transform(base_from_optical_value)
    )
    rotation = current_base_from_goal_base[:3, :3]
    return {
        "x": float(current_base_from_goal_base[0, 3]),
        "y": float(current_base_from_goal_base[1, 3]),
        "yaw": normalize_angle(math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))),
        "transform": current_base_from_goal_base,
    }


def relative_pose_from_world_goal(
    robot_x: float,
    robot_y: float,
    robot_yaw: float,
    goal_x: float,
    goal_y: float,
    goal_yaw: float,
) -> tuple[float, float, float]:
    """Express an odom/map-frame SE(2) goal in the current base frame."""
    delta_x = goal_x - robot_x
    delta_y = goal_y - robot_y
    cosine = math.cos(robot_yaw)
    sine = math.sin(robot_yaw)
    return (
        cosine * delta_x + sine * delta_y,
        -sine * delta_x + cosine * delta_y,
        normalize_angle(goal_yaw - robot_yaw),
    )


def world_goal_from_relative_pose(
    robot_x: float,
    robot_y: float,
    robot_yaw: float,
    relative_x: float,
    relative_y: float,
    relative_yaw: float,
) -> tuple[float, float, float]:
    """Lift a base-relative SE(2) goal into odometry coordinates."""
    cosine = math.cos(robot_yaw)
    sine = math.sin(robot_yaw)
    return (
        robot_x + cosine * relative_x - sine * relative_y,
        robot_y + sine * relative_x + cosine * relative_y,
        normalize_angle(robot_yaw + relative_yaw),
    )

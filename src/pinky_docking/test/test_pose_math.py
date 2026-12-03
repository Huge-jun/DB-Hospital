import math

import numpy as np

from pinky_docking.pose_math import (
    default_base_from_optical,
    invert_transform,
    matrix_to_rodrigues,
    relative_goal_in_base,
    transform_from_pose,
)


def planar_transform(x: float, y: float, yaw: float) -> np.ndarray:
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    value = np.eye(4)
    value[:3, :3] = [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
    value[:3, 3] = [x, y, 0.0]
    return value


def test_equal_marker_poses_produce_zero_goal():
    rvec = np.array([-0.16, -2.82, 0.39])
    tvec = np.array([-0.027, 0.130, 0.843])
    goal = relative_goal_in_base(
        rvec, tvec, rvec, tvec, default_base_from_optical()
    )
    assert np.allclose([goal["x"], goal["y"], goal["yaw"]], 0.0, atol=1e-9)


def test_physical_camera_roll_maps_image_right_to_robot_left():
    base_from_optical = default_base_from_optical()
    optical_right_axis_in_base = base_from_optical[:3, 0]
    assert optical_right_axis_in_base[1] > 0.99


def test_full_marker_transform_recovers_base_goal_pose():
    base_from_optical = default_base_from_optical()
    reference_rvec = np.array([-0.16, -2.82, 0.39])
    reference_tvec = np.array([-0.027, 0.130, 0.843])
    reference_camera_from_marker = transform_from_pose(
        reference_rvec, reference_tvec
    )
    expected = planar_transform(0.24, -0.11, math.radians(13.0))
    current_camera_from_marker = (
        invert_transform(base_from_optical)
        @ expected
        @ base_from_optical
        @ reference_camera_from_marker
    )
    current_rvec = matrix_to_rodrigues(current_camera_from_marker[:3, :3])
    current_tvec = current_camera_from_marker[:3, 3]

    goal = relative_goal_in_base(
        current_rvec,
        current_tvec,
        reference_rvec,
        reference_tvec,
        base_from_optical,
    )
    assert math.isclose(goal["x"], 0.24, abs_tol=1e-8)
    assert math.isclose(goal["y"], -0.11, abs_tol=1e-8)
    assert math.isclose(goal["yaw"], math.radians(13.0), abs_tol=1e-8)

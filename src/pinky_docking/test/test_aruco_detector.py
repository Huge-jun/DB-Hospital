import cv2
import numpy as np

from pinky_docking.aruco_detector import MarkerDetector


def test_ippe_selects_positive_low_reprojection_pose():
    camera_matrix = np.array(
        [[652.0, 0.0, 352.0], [0.0, 656.0, 220.0], [0.0, 0.0, 1.0]]
    )
    distortion = np.zeros((5, 1))
    detector = MarkerDetector("4X4_50", 0.05, camera_matrix, distortion)
    half = 0.025
    object_points = np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float32,
    )
    expected_rvec = np.array([[-0.12], [0.18], [0.03]])
    expected_tvec = np.array([[0.04], [0.10], [0.85]])
    image_points, _ = cv2.projectPoints(
        object_points,
        expected_rvec,
        expected_tvec,
        camera_matrix,
        distortion,
    )
    rvec, tvec, error = detector._estimate_pose(image_points.reshape(4, 2))
    projected, _ = cv2.projectPoints(
        object_points, rvec, tvec, camera_matrix, distortion
    )

    assert tvec.reshape(3)[2] > 0.0
    assert error < 1e-3
    assert np.allclose(projected.reshape(4, 2), image_points.reshape(4, 2), atol=1e-3)

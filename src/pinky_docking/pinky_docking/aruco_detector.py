"""Small ArUco pose detector used by the docking tracker node."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import yaml


DICTIONARIES = {
    "4X4_50": "DICT_4X4_50",
    "4X4_100": "DICT_4X4_100",
    "4X4_250": "DICT_4X4_250",
    "4X4_1000": "DICT_4X4_1000",
    "5X5_50": "DICT_5X5_50",
    "5X5_100": "DICT_5X5_100",
    "5X5_250": "DICT_5X5_250",
    "5X5_1000": "DICT_5X5_1000",
    "6X6_50": "DICT_6X6_50",
    "6X6_100": "DICT_6X6_100",
    "6X6_250": "DICT_6X6_250",
    "6X6_1000": "DICT_6X6_1000",
    "7X7_50": "DICT_7X7_50",
    "7X7_100": "DICT_7X7_100",
    "7X7_250": "DICT_7X7_250",
    "7X7_1000": "DICT_7X7_1000",
    "ARUCO_ORIGINAL": "DICT_ARUCO_ORIGINAL",
    "APRILTAG_16H5": "DICT_APRILTAG_16h5",
    "APRILTAG_25H9": "DICT_APRILTAG_25h9",
    "APRILTAG_36H10": "DICT_APRILTAG_36h10",
    "APRILTAG_36H11": "DICT_APRILTAG_36h11",
}


def load_calibration(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a ROS camera_calibration YAML file."""
    try:
        with path.open("r", encoding="utf-8") as stream:
            document = yaml.safe_load(stream)
        camera_matrix = np.asarray(
            document["camera_matrix"]["data"], dtype=np.float64
        ).reshape(3, 3)
        distortion = np.asarray(
            document["distortion_coefficients"]["data"], dtype=np.float64
        ).reshape(-1, 1)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"카메라 보정 파일을 읽을 수 없습니다: {path}: {exc}") from exc
    return camera_matrix, distortion


def rotation_to_euler_degrees(rotation_matrix: np.ndarray) -> tuple[float, ...]:
    sy = math.hypot(rotation_matrix[0, 0], rotation_matrix[1, 0])
    if sy >= 1e-6:
        roll = math.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
        pitch = math.atan2(-rotation_matrix[2, 0], sy)
        yaw = math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    else:
        roll = math.atan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
        pitch = math.atan2(-rotation_matrix[2, 0], sy)
        yaw = 0.0
    return tuple(math.degrees(value) for value in (roll, pitch, yaw))


def horizontal_heading_degrees(rotation_matrix: np.ndarray) -> float:
    """Return marker-plane heading in the camera horizontal plane.

    OpenCV camera axes are +x right, +y down and +z forward.  The marker's
    +z normal points toward the camera for the installed marker, so its
    opposite vector describes the direction from the camera into the marker
    face.  Projecting that vector onto the camera x-z plane gives a heading
    with positive values to the robot's left.
    """
    normal = rotation_matrix[:, 2].copy()
    if normal[2] > 0.0:
        normal *= -1.0
    return math.degrees(math.atan2(float(normal[0]), float(-normal[2])))


class MarkerDetector:
    """Detect one or more markers and estimate their camera-relative poses."""

    def __init__(
        self,
        dictionary_name: str,
        marker_length: float,
        camera_matrix: np.ndarray,
        distortion: np.ndarray,
    ) -> None:
        if not hasattr(cv2, "aruco"):
            raise RuntimeError(
                "현재 OpenCV에는 aruco 모듈이 없습니다. opencv-contrib이 필요합니다."
            )
        if dictionary_name not in DICTIONARIES:
            raise ValueError(f"지원하지 않는 ArUco 사전입니다: {dictionary_name}")
        dictionary_id = getattr(cv2.aruco, DICTIONARIES[dictionary_name])
        self.dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
        if hasattr(cv2.aruco, "DetectorParameters"):
            self.parameters = cv2.aruco.DetectorParameters()
        else:
            self.parameters = cv2.aruco.DetectorParameters_create()
        self.detector = (
            cv2.aruco.ArucoDetector(self.dictionary, self.parameters)
            if hasattr(cv2.aruco, "ArucoDetector")
            else None
        )
        self.marker_length = marker_length
        self.camera_matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
        self.distortion = np.asarray(distortion, dtype=np.float64).reshape(-1, 1)
        self._previous_poses: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def detect(self, frame: np.ndarray) -> list[dict]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.detector is not None:
            corners, ids, _ = self.detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(
                gray, self.dictionary, parameters=self.parameters
            )
        if ids is None:
            return []

        markers = []
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            points = marker_corners.reshape(4, 2).astype(np.float32)
            # Sub-pixel corners materially improve pose stability for the 5 cm
            # marker at roughly 0.8--1.0 m range.
            cv2.cornerSubPix(
                gray,
                points,
                (3, 3),
                (-1, -1),
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
            )
            marker_number = int(marker_id)
            rvec, tvec, reprojection_error = self._estimate_pose(
                points, self._previous_poses.get(marker_number)
            )
            if rvec is None:
                continue
            self._previous_poses[marker_number] = (rvec.copy(), tvec.copy())
            rotation_matrix, _ = cv2.Rodrigues(rvec)
            x_coordinates = points[:, 0]
            y_coordinates = points[:, 1]
            area = 0.5 * abs(
                float(
                    np.dot(x_coordinates, np.roll(y_coordinates, 1))
                    - np.dot(y_coordinates, np.roll(x_coordinates, 1))
                )
            )
            # A dimensionless confidence used for gating/filtering, not as an
            # uncertainty covariance.  It uses both observed geometry and all
            # four solvePnP corner residuals.
            area_score = min(1.0, area / 800.0)
            reprojection_score = math.exp(-0.5 * (reprojection_error / 2.0) ** 2)
            markers.append(
                {
                    "id": marker_number,
                    "center": points.mean(axis=0),
                    "corners": points.copy(),
                    "area_px2": area,
                    "rvec": rvec.reshape(3),
                    "tvec": tvec.reshape(3),
                    "reprojection_error_px": reprojection_error,
                    "pose_quality": area_score * reprojection_score,
                    "rpy": rotation_to_euler_degrees(rotation_matrix),
                    "horizontal_heading_deg": horizontal_heading_degrees(
                        rotation_matrix
                    ),
                }
            )
        return markers

    def _estimate_pose(
        self,
        points: np.ndarray,
        previous_pose: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None, float]:
        half = self.marker_length / 2.0
        object_points = np.array(
            [
                [-half, half, 0.0],
                [half, half, 0.0],
                [half, -half, 0.0],
                [-half, -half, 0.0],
            ],
            dtype=np.float32,
        )
        candidates: list[tuple[float, np.ndarray, np.ndarray]] = []
        try:
            result = cv2.solvePnPGeneric(
                object_points,
                points.astype(np.float32),
                self.camera_matrix,
                self.distortion,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            ok, rotation_vectors, translation_vectors = result[:3]
            if ok:
                for rotation_vector, translation_vector in zip(
                    rotation_vectors, translation_vectors
                ):
                    if float(np.asarray(translation_vector).reshape(3)[2]) <= 0.0:
                        continue
                    error = self._reprojection_error(
                        object_points, points, rotation_vector, translation_vector
                    )
                    candidates.append((error, rotation_vector, translation_vector))
        except (AttributeError, cv2.error):
            candidates = []

        if not candidates:
            ok, rotation_vector, translation_vector = cv2.solvePnP(
                object_points,
                points.astype(np.float32),
                self.camera_matrix,
                self.distortion,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            if not ok or float(translation_vector.reshape(3)[2]) <= 0.0:
                return None, None, math.inf
            error = self._reprojection_error(
                object_points, points, rotation_vector, translation_vector
            )
            candidates.append((error, rotation_vector, translation_vector))

        minimum_error = min(candidate[0] for candidate in candidates)
        plausible = [
            candidate for candidate in candidates if candidate[0] <= minimum_error + 0.5
        ]
        if previous_pose is None or len(plausible) == 1:
            error, rotation_vector, translation_vector = min(
                plausible, key=lambda candidate: candidate[0]
            )
        else:
            previous_rotation, _ = cv2.Rodrigues(previous_pose[0])

            def continuity_score(candidate) -> float:
                _, candidate_rvec, candidate_tvec = candidate
                candidate_rotation, _ = cv2.Rodrigues(candidate_rvec)
                relative_rotation = previous_rotation.T @ candidate_rotation
                cosine = max(
                    -1.0,
                    min(1.0, (float(np.trace(relative_rotation)) - 1.0) / 2.0),
                )
                rotation_change = math.acos(cosine)
                translation_change = float(
                    np.linalg.norm(candidate_tvec.reshape(3) - previous_pose[1].reshape(3))
                )
                return rotation_change + 5.0 * translation_change

            error, rotation_vector, translation_vector = min(
                plausible, key=continuity_score
            )
        return rotation_vector, translation_vector, float(error)

    def _reprojection_error(
        self,
        object_points: np.ndarray,
        image_points: np.ndarray,
        rotation_vector: np.ndarray,
        translation_vector: np.ndarray,
    ) -> float:
        projected, _ = cv2.projectPoints(
            object_points,
            rotation_vector,
            translation_vector,
            self.camera_matrix,
            self.distortion,
        )
        residual = projected.reshape(4, 2) - image_points.reshape(4, 2)
        return float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))

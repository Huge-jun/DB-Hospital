"""Reference loading and full-pose filtering for ArUco docking."""

from __future__ import annotations

from collections.abc import Iterable
import math
from pathlib import Path

import numpy as np
import yaml

from .pose_math import (
    default_base_from_optical,
    mean_rotation_vectors,
    relative_goal_in_base,
)


def normalize_degrees(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def _vector(mapping: dict, names: tuple[str, str, str]) -> np.ndarray:
    return np.array([mapping[name] for name in names], dtype=np.float64)


def load_reference(path: Path) -> dict:
    """Load the saved 6-DoF marker pose and camera-to-base extrinsic."""
    try:
        with path.open("r", encoding="utf-8") as stream:
            document = yaml.safe_load(stream)
        marker = document["marker"]
        pose = document["reference_pose"]
        camera = document["camera"]
        translation = _vector(pose["translation_m"], ("x", "y", "z"))
        rotation_vector = _vector(
            pose["rotation_vector_rad"], ("x", "y", "z")
        )

        extrinsic = camera.get("base_from_optical", {})
        if extrinsic:
            translation_config = extrinsic["translation_m"]
            base_from_optical = np.eye(4, dtype=np.float64)
            base_from_optical[:3, :3] = np.asarray(
                extrinsic["rotation_matrix"], dtype=np.float64
            ).reshape(3, 3)
            base_from_optical[:3, 3] = _vector(
                translation_config, ("x", "y", "z")
            )
        else:
            base_from_optical = default_base_from_optical()

        reference_marker_in_base = base_from_optical @ np.array(
            [translation[0], translation[1], translation[2], 1.0],
            dtype=np.float64,
        )

        return {
            "marker_id": int(marker["id"]),
            "dictionary": str(marker["dictionary"]),
            "marker_length": float(marker["length_m"]),
            "width": int(camera["width"]),
            "height": int(camera["height"]),
            "translation": translation,
            "rotation_vector": rotation_vector,
            "base_from_optical": base_from_optical,
            "reference_marker_base_x": float(reference_marker_in_base[0]),
            "reference_marker_base_y": float(reference_marker_in_base[1]),
            "x": float(translation[0]),
            "y": float(translation[1]),
            "z": float(translation[2]),
            "center_x": float(pose["image_center_px"]["x"]),
            "center_y": float(pose["image_center_px"]["y"]),
        }
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"도킹 기준 파일을 읽을 수 없습니다: {path}: {exc}") from exc


def filtered_pose_measurement(samples: Iterable[dict], reference: dict) -> dict:
    """Filter marker fields and compute the target pose in ``base_link``.

    Translation, corners, reprojection error and geometry use robust medians.
    Rotation is averaged on SO(3), so the axis-angle +/-pi boundary cannot
    produce a false heading flip.
    """
    values = list(samples)
    if not values:
        raise ValueError("중앙값을 계산할 ArUco 측정값이 없습니다.")

    translation = np.median(
        np.asarray([value["tvec"] for value in values], dtype=np.float64), axis=0
    )
    rotation_vector = mean_rotation_vectors(
        [np.asarray(value["rvec"], dtype=np.float64) for value in values]
    )
    center = np.median(
        np.asarray([value["center"] for value in values], dtype=np.float64), axis=0
    )
    corners = np.median(
        np.asarray([value["corners"] for value in values], dtype=np.float64), axis=0
    )
    reprojection_error = float(
        np.median([value["reprojection_error_px"] for value in values])
    )
    marker_area = float(np.median([value["area_px2"] for value in values]))
    pose_quality = float(np.median([value["pose_quality"] for value in values]))

    goal = relative_goal_in_base(
        rotation_vector,
        translation,
        reference["rotation_vector"],
        reference["translation"],
        reference["base_from_optical"],
    )
    marker_in_base = reference["base_from_optical"] @ np.array(
        [translation[0], translation[1], translation[2], 1.0], dtype=np.float64
    )
    marker_bearing = math.atan2(
        float(marker_in_base[1]), float(marker_in_base[0])
    )
    longitudinal_error = (
        float(marker_in_base[0]) - reference["reference_marker_base_x"]
    )
    lateral_error = (
        float(marker_in_base[1]) - reference["reference_marker_base_y"]
    )

    return {
        "goal_x": float(goal["x"]),
        "goal_y": float(goal["y"]),
        "goal_yaw_rad": float(goal["yaw"]),
        "marker_tvec": translation,
        "marker_rvec": rotation_vector,
        "marker_center": center,
        "marker_corners": corners.reshape(8),
        "marker_area_px2": marker_area,
        "reprojection_error_px": reprojection_error,
        "pose_quality": pose_quality,
        "marker_bearing_rad": marker_bearing,
        "marker_base_x": float(marker_in_base[0]),
        "marker_base_y": float(marker_in_base[1]),
        # Translation-only reference errors.  These deliberately remain
        # independent of marker yaw so straight longitudinal docking does not
        # turn into a large lateral SE(3) maneuver.
        "error_x": lateral_error,
        "error_z": longitudinal_error,
        "error_yaw_deg": math.degrees(float(goal["yaw"])),
        "center_error_x_px": float(center[0]) - reference["center_x"],
    }


def median_error(samples: Iterable[dict], reference: dict) -> dict:
    """Compatibility alias for code migrated from the planar filter."""
    return filtered_pose_measurement(samples, reference)

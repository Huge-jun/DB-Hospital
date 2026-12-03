from pathlib import Path

import numpy as np

from pinky_docking.tracking import filtered_pose_measurement, load_reference


def test_saved_reference_has_zero_direct_translation_error():
    reference_path = (
        Path(__file__).resolve().parents[1] / "config" / "docking_reference.yaml"
    )
    reference = load_reference(reference_path)
    sample = {
        "tvec": reference["translation"].copy(),
        "rvec": reference["rotation_vector"].copy(),
        "center": np.array([reference["center_x"], reference["center_y"]]),
        "corners": np.zeros((4, 2), dtype=np.float64),
        "reprojection_error_px": 0.1,
        "area_px2": 1000.0,
        "pose_quality": 1.0,
    }

    result = filtered_pose_measurement([sample], reference)

    assert abs(result["error_z"]) < 1e-9
    assert abs(result["error_x"]) < 1e-9
    assert abs(result["goal_x"]) < 1e-9
    assert abs(result["goal_y"]) < 1e-9

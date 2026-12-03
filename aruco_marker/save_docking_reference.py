#!/usr/bin/env python3
"""Measure an ArUco marker at the dock and save its reference pose to YAML."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from aruco_viewer import (
    DICTIONARIES,
    MarkerDetector,
    load_calibration,
    rotation_to_euler_degrees,
)


def build_parser() -> argparse.ArgumentParser:
    directory = Path(__file__).resolve().parent
    docking_config = directory.parent / "pinky_docking" / "config"
    parser = argparse.ArgumentParser(
        description=(
            "도킹된 상태에서 지정한 ArUco 마커를 반복 측정하고 "
            "기준 상대 자세를 YAML로 저장합니다."
        )
    )
    parser.add_argument("--marker-id", type=int, required=True, help="저장할 마커 ID")
    parser.add_argument(
        "--marker-length",
        type=float,
        default=0.05,
        metavar="METERS",
        help="마커 한 변의 실제 길이(m, 기본값: 0.05)",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=docking_config / "camera_calibration.yaml",
        help="카메라 보정 YAML (기본값: pinky_docking/config/camera_calibration.yaml)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=docking_config / "docking_reference.yaml",
        help="저장할 기준 자세 YAML",
    )
    parser.add_argument(
        "--dictionary",
        choices=sorted(DICTIONARIES),
        default="4X4_50",
        help="ArUco 사전 (기본값: 4X4_50)",
    )
    parser.add_argument("--width", type=int, default=640, help="카메라 너비")
    parser.add_argument("--height", type=int, default=480, help="카메라 높이")
    parser.add_argument("--fps", type=float, default=10.0, help="카메라 FPS")
    parser.add_argument("--samples", type=int, default=60, help="유효 프레임 수")
    parser.add_argument("--timeout", type=float, default=30.0, help="제한 시간(초)")
    parser.add_argument("--warmup", type=float, default=2.0, help="안정화 시간(초)")
    parser.add_argument("--camera-forward", type=float, default=0.03317)
    parser.add_argument("--camera-left", type=float, default=0.0)
    parser.add_argument("--camera-height", type=float, default=0.03543)
    parser.add_argument(
        "--camera-tilt-deg", type=float, default=8.0, help="아래 방향 카메라 경사"
    )
    parser.add_argument(
        "--camera-roll-deg",
        type=float,
        default=180.0,
        help="optical 축 기준 카메라 roll (Pinky 기본값: 180deg)",
    )
    return parser


def robust_mask(values: np.ndarray, threshold: float = 3.5) -> np.ndarray:
    """Select rows using a median absolute deviation score."""
    median = np.median(values, axis=0)
    deviation = np.abs(values - median)
    mad = np.median(deviation, axis=0)
    scale = np.where(mad > 1e-9, 1.4826 * mad, np.inf)
    return np.all(deviation / scale <= threshold, axis=1)


def float_list(values) -> list[float]:
    return [float(value) for value in np.asarray(values).reshape(-1)]


def horizontal_heading_degrees(rvec: np.ndarray) -> float:
    rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    normal = rotation[:, 2].copy()
    if normal[2] > 0.0:
        normal *= -1.0
    return float(np.degrees(np.arctan2(normal[0], -normal[2])))


def normalize_degrees(values):
    return (np.asarray(values, dtype=np.float64) + 180.0) % 360.0 - 180.0


def summarize(samples: list[dict]) -> tuple[dict, int]:
    tvecs = np.asarray([sample["tvec"] for sample in samples], dtype=np.float64)
    rvecs = np.asarray([sample["rvec"] for sample in samples], dtype=np.float64)
    centers = np.asarray([sample["center"] for sample in samples], dtype=np.float64)

    # Axis-angle rotation vectors can represent nearly identical rotations on
    # opposite sides of the +/-pi boundary.  Reject translation outliers here
    # and summarize heading circularly below instead of taking an rvec median.
    mask = robust_mask(tvecs) & robust_mask(centers)
    if int(mask.sum()) < max(5, len(samples) // 2):
        mask = np.ones(len(samples), dtype=bool)

    kept_tvecs = tvecs[mask]
    kept_rvecs = rvecs[mask]
    kept_centers = centers[mask]
    tvec = np.median(kept_tvecs, axis=0)
    rotations = np.asarray(
        [cv2.Rodrigues(value.reshape(3, 1))[0] for value in kept_rvecs]
    )
    left, _, right = np.linalg.svd(np.sum(rotations, axis=0))
    mean_rotation = left @ right
    if np.linalg.det(mean_rotation) < 0.0:
        left[:, -1] *= -1.0
        mean_rotation = left @ right
    rvec = cv2.Rodrigues(mean_rotation)[0].reshape(3)
    headings = np.asarray([horizontal_heading_degrees(value) for value in kept_rvecs])
    heading_radians = np.radians(headings)
    horizontal_heading = float(
        np.degrees(
            np.arctan2(
                np.mean(np.sin(heading_radians)),
                np.mean(np.cos(heading_radians)),
            )
        )
    )
    heading_deviations = normalize_degrees(headings - horizontal_heading)
    roll, pitch, yaw = rotation_to_euler_degrees(mean_rotation)

    reference = {
        "translation_m": {
            "x": float(tvec[0]),
            "y": float(tvec[1]),
            "z": float(tvec[2]),
        },
        "rotation_vector_rad": {
            "x": float(rvec[0]),
            "y": float(rvec[1]),
            "z": float(rvec[2]),
        },
        "rpy_deg": {
            "roll": float(roll),
            "pitch": float(pitch),
            "yaw": float(yaw),
        },
        "horizontal_heading_deg": horizontal_heading,
        "distance_m": float(np.linalg.norm(tvec)),
        "image_center_px": {
            "x": float(np.median(kept_centers[:, 0])),
            "y": float(np.median(kept_centers[:, 1])),
        },
        "measurement_stddev": {
            "translation_m": float_list(np.std(kept_tvecs, axis=0)),
            "rotation_vector_rad": float_list(np.std(kept_rvecs, axis=0)),
            "horizontal_heading_deg": float(np.std(heading_deviations)),
        },
    }
    return reference, int(mask.sum())


def save_yaml(args, reference: dict, accepted: int, collected: int) -> None:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML이 필요합니다: python3 -m pip install PyYAML") from exc

    tilt = np.radians(args.camera_tilt_deg)
    cosine = float(np.cos(tilt))
    sine = float(np.sin(tilt))
    roll = np.radians(args.camera_roll_deg)
    nominal_rotation = np.array(
        [[0.0, -sine, cosine], [-1.0, 0.0, 0.0], [0.0, -cosine, -sine]]
    )
    roll_rotation = np.array(
        [
            [np.cos(roll), -np.sin(roll), 0.0],
            [np.sin(roll), np.cos(roll), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    base_from_optical_rotation = (nominal_rotation @ roll_rotation).reshape(-1)
    document = {
        "format_version": 1,
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "marker": {
            "id": args.marker_id,
            "dictionary": args.dictionary,
            "length_m": args.marker_length,
        },
        "camera": {
            "width": args.width,
            "height": args.height,
            "calibration_file": str(args.calibration.resolve()),
            "pose_frame": "camera_optical_frame",
            "axis_convention": "OpenCV: +x right, +y down, +z forward",
            "base_from_optical": {
                "translation_m": {
                    "x": args.camera_forward,
                    "y": args.camera_left,
                    "z": args.camera_height,
                },
                "rotation_matrix": [
                    float(value) for value in base_from_optical_rotation
                ],
            },
        },
        "reference_pose": reference,
        "sampling": {
            "collected_frames": collected,
            "accepted_frames": accepted,
            "method": "median with 3.5-MAD outlier rejection",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(document, stream, allow_unicode=True, sort_keys=False)


def validate_args(args) -> None:
    if args.marker_id < 0:
        raise SystemExit("--marker-id는 0 이상이어야 합니다.")
    if args.marker_length <= 0:
        raise SystemExit("--marker-length는 0보다 커야 합니다.")
    if min(args.width, args.height, args.fps, args.samples, args.timeout) <= 0:
        raise SystemExit("width, height, fps, samples, timeout은 0보다 커야 합니다.")
    if args.warmup < 0:
        raise SystemExit("--warmup은 0 이상이어야 합니다.")
    if not args.calibration.is_file():
        raise SystemExit(f"카메라 보정 파일이 없습니다: {args.calibration}")


def main() -> int:
    args = build_parser().parse_args()
    validate_args(args)

    args.print_interval = 0.0
    args.show_rejected = False
    args.no_panel = True
    args.minimal_overlay = True
    detector = MarkerDetector(args)
    camera_matrix, distortion = load_calibration(args.calibration)
    detector.set_calibration(camera_matrix, distortion)

    try:
        from picamera2 import Picamera2
    except ImportError:
        print("오류: Raspberry Pi의 Picamera2가 필요합니다.", file=sys.stderr)
        return 1

    camera = None
    samples: list[dict] = []
    try:
        camera = Picamera2()
        configuration = camera.create_video_configuration(
            main={"size": (args.width, args.height), "format": "RGB888"},
            controls={"FrameRate": args.fps},
            buffer_count=4,
            display=None,
            encode=None,
        )
        camera.configure(configuration)
        camera.start()
        print(f"[도킹 기준] 카메라 안정화 중... ({args.warmup:g}초)")
        time.sleep(args.warmup)
        print(
            f"[도킹 기준] ID {args.marker_id} 측정 시작: "
            f"{args.samples}프레임, 제한 {args.timeout:g}초"
        )

        deadline = time.monotonic() + args.timeout
        last_report = 0
        while len(samples) < args.samples and time.monotonic() < deadline:
            frame = camera.capture_array("main")
            _, markers = detector.process(frame)
            target = next(
                (
                    marker
                    for marker in markers
                    if marker["id"] == args.marker_id and marker["tvec"] is not None
                ),
                None,
            )
            if target is None:
                continue
            samples.append(
                {
                    "tvec": np.asarray(target["tvec"], dtype=np.float64),
                    "rvec": np.asarray(target["rvec"], dtype=np.float64).reshape(3),
                    "center": np.asarray(target["center"], dtype=np.float64),
                }
            )
            if len(samples) == args.samples or len(samples) - last_report >= 10:
                print(f"[도킹 기준] 수집 {len(samples)}/{args.samples}")
                last_report = len(samples)
    except KeyboardInterrupt:
        print("\n[도킹 기준] 사용자 중단")
    except RuntimeError as exc:
        print(
            f"오류: 카메라를 열거나 측정할 수 없습니다: {exc}\n"
            "다른 카메라 프로그램이 실행 중인지 확인하세요.",
            file=sys.stderr,
        )
        return 1
    finally:
        if camera is not None:
            try:
                camera.stop()
                camera.close()
            except Exception:
                pass

    minimum = min(20, args.samples)
    if len(samples) < minimum:
        print(
            f"오류: 유효 샘플이 부족합니다 ({len(samples)}/{minimum}). "
            "마커 ID, 조명, 거리와 카메라 시야를 확인하세요.",
            file=sys.stderr,
        )
        return 1

    reference, accepted = summarize(samples)
    try:
        save_yaml(args, reference, accepted, len(samples))
    except (OSError, RuntimeError) as exc:
        print(f"오류: YAML 저장 실패: {exc}", file=sys.stderr)
        return 1

    xyz = reference["translation_m"]
    rpy = reference["rpy_deg"]
    print(f"[도킹 기준] 저장 완료: {args.output.resolve()}")
    print(
        "[도킹 기준] "
        f"XYZ=({xyz['x']:+.4f}, {xyz['y']:+.4f}, {xyz['z']:+.4f}) m, "
        f"RPY=({rpy['roll']:+.2f}, {rpy['pitch']:+.2f}, {rpy['yaw']:+.2f}) deg, "
        f"수평접근각={reference['horizontal_heading_deg']:+.2f}deg, "
        f"채택={accepted}/{len(samples)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

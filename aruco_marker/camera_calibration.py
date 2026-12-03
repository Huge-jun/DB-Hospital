#!/usr/bin/env python3
"""Calibrate Pinky's Pi Camera with a checkerboard and save a ROS-style YAML."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from pinky_aruco_lcd import (
    LCD_HEIGHT,
    LCD_WIDTH,
    load_lcd_class,
    prepare_for_pinky_lcd,
    put_text,
)


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Pinky Pi Camera로 체커보드 자세를 자동 수집하고 "
            "camera_calibration.yaml을 생성합니다."
        )
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=7,
        help="체커보드 가로 내부 코너 수 (기본값: 7)",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=7,
        help="체커보드 세로 내부 코너 수 (기본값: 7)",
    )
    parser.add_argument(
        "--square-size",
        type=float,
        default=0.020,
        metavar="METERS",
        help="체커보드 한 칸의 실제 길이(m, 기본값: 0.020)",
    )
    parser.add_argument("--width", type=int, default=640, help="보정 영상 너비")
    parser.add_argument("--height", type=int, default=480, help="보정 영상 높이")
    parser.add_argument("--fps", type=float, default=10.0, help="카메라/LCD FPS")
    parser.add_argument(
        "--samples", type=int, default=25, help="수집할 서로 다른 자세 수"
    )
    parser.add_argument(
        "--capture-interval",
        type=float,
        default=0.8,
        metavar="SECONDS",
        help="자동 수집 사이의 최소 시간",
    )
    parser.add_argument(
        "--min-movement",
        type=float,
        default=0.035,
        metavar="RATIO",
        help="중복 자세 방지를 위한 코너 평균 이동량/화면 대각선 비율",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "camera_calibration.yaml",
        help="생성할 YAML 경로",
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="수집에 사용한 원본 프레임도 calibration_images/에 저장",
    )
    parser.add_argument(
        "--backlight", type=int, default=100, help="LCD 밝기 0~100"
    )
    return parser


def find_checkerboard(gray, pattern_size):
    """Return sub-pixel checkerboard corners, preferring the robust SB detector."""
    if hasattr(cv2, "findChessboardCornersSB"):
        flags = cv2.CALIB_CB_NORMALIZE_IMAGE
        found, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags=flags)
        return found, corners

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if found:
        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001,
        )
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return found, corners


def is_distinct_pose(corners, saved_corners, image_diagonal, min_ratio):
    """Reject a stationary checkerboard while accepting translated/tilted views."""
    if not saved_corners:
        return True
    threshold = image_diagonal * min_ratio
    current = corners.reshape(-1, 2)
    for previous in saved_corners:
        movement = np.linalg.norm(current - previous.reshape(-1, 2), axis=1).mean()
        if movement < threshold:
            return False
    return True


def orient_for_lcd(frame):
    """Apply Pinky's fixed camera-to-LCD orientation without mirroring."""
    screen = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    screen = cv2.resize(screen, (LCD_WIDTH, LCD_HEIGHT), interpolation=cv2.INTER_AREA)
    return cv2.rotate(screen, cv2.ROTATE_180)


def make_capture_screen(frame, found, accepted, target, status):
    screen = orient_for_lcd(frame)
    shade = screen.copy()
    cv2.rectangle(shade, (0, 0), (LCD_WIDTH, 48), (0, 0, 0), -1)
    cv2.addWeighted(shade, 0.68, screen, 0.32, 0, screen)
    color = (80, 255, 80) if found else (80, 180, 255)
    put_text(screen, f"CALIBRATION {accepted}/{target}", (5, 18), 0.42, color)
    put_text(screen, status, (5, 40), 0.38)
    return screen


def make_result_screen(rms, mean_error, output_path):
    screen = np.zeros((LCD_HEIGHT, LCD_WIDTH, 3), dtype=np.uint8)
    put_text(screen, "CALIBRATION DONE", (21, 80), 0.58, (80, 255, 80))
    put_text(screen, f"RMS: {rms:.3f} px", (40, 130), 0.48)
    put_text(screen, f"MEAN: {mean_error:.3f} px", (28, 160), 0.45)
    put_text(screen, "SAVED:", (5, 215), 0.4, (0, 255, 255))
    put_text(screen, output_path.name[:26], (5, 238), 0.35)
    put_text(screen, "Ctrl+C / finished", (34, 285), 0.38)
    return screen


def create_object_points(cols, rows, square_size):
    points = np.zeros((rows * cols, 3), dtype=np.float32)
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    points *= square_size
    return points


def reprojection_errors(object_points, image_points, rvecs, tvecs, matrix, distortion):
    errors = []
    for object_view, observed, rvec, tvec in zip(
        object_points, image_points, rvecs, tvecs
    ):
        projected, _ = cv2.projectPoints(
            object_view, rvec, tvec, matrix, distortion
        )
        delta = observed.reshape(-1, 2) - projected.reshape(-1, 2)
        errors.append(float(np.sqrt(np.mean(np.sum(delta * delta, axis=1)))))
    return errors


def save_calibration_yaml(
    output_path, image_size, matrix, distortion, rms, view_errors
):
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML이 없습니다. 'python3 -m pip install PyYAML'로 설치하세요."
        ) from exc

    width, height = image_size
    fx = float(matrix[0, 0])
    fy = float(matrix[1, 1])
    cx = float(matrix[0, 2])
    cy = float(matrix[1, 2])
    data = {
        "image_width": int(width),
        "image_height": int(height),
        "camera_name": "pinky_picamera",
        "camera_matrix": {
            "rows": 3,
            "cols": 3,
            "data": [float(value) for value in matrix.reshape(-1)],
        },
        "distortion_model": "plumb_bob",
        "distortion_coefficients": {
            "rows": 1,
            "cols": int(distortion.size),
            "data": [float(value) for value in distortion.reshape(-1)],
        },
        "rectification_matrix": {
            "rows": 3,
            "cols": 3,
            "data": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        },
        "projection_matrix": {
            "rows": 3,
            "cols": 4,
            "data": [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0],
        },
        "calibration_rms_error": float(rms),
        "mean_reprojection_error": float(np.mean(view_errors)),
        "per_view_reprojection_errors": [float(value) for value in view_errors],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(data, stream, sort_keys=False, default_flow_style=False)


def validate_args(args):
    if args.cols < 2 or args.rows < 2:
        raise SystemExit("--cols와 --rows는 각각 2 이상이어야 합니다.")
    if args.square_size <= 0:
        raise SystemExit("--square-size는 0보다 커야 합니다.")
    if args.width <= 0 or args.height <= 0 or args.fps <= 0:
        raise SystemExit("width, height, fps는 0보다 커야 합니다.")
    if args.samples < 8:
        raise SystemExit("안정적인 보정을 위해 --samples는 8 이상이어야 합니다.")
    if args.capture_interval < 0 or args.min_movement < 0:
        raise SystemExit("capture-interval과 min-movement는 0 이상이어야 합니다.")
    if not 0 <= args.backlight <= 100:
        raise SystemExit("--backlight는 0~100 범위여야 합니다.")


def main():
    args = build_parser().parse_args()
    validate_args(args)

    try:
        from picamera2 import Picamera2
    except ImportError as exc:
        print(
            "오류: Picamera2가 없습니다. "
            "'sudo apt install python3-picamera2'로 설치하세요.",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    try:
        LCD = load_lcd_class()
    except RuntimeError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    pattern_size = (args.cols, args.rows)
    object_template = create_object_points(
        args.cols, args.rows, args.square_size
    )
    image_points = []
    object_points = []
    camera = None
    lcd = None
    image_directory = args.output.parent / "calibration_images"
    last_capture = 0.0
    image_diagonal = float(np.hypot(args.width, args.height))

    print(
        f"[Calibration] 내부 코너 {args.cols}x{args.rows}, "
        f"한 칸 {args.square_size * 1000:.1f}mm"
    )
    print(
        "[Calibration] 보드를 화면의 중앙/모서리로 옮기고 "
        "좌우·상하로 기울여 주세요. 자동으로 수집합니다."
    )
    print("[Calibration] 중단: Ctrl+C")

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
        time.sleep(1.0)

        lcd = LCD()
        lcd.set_backlight(args.backlight)

        while len(image_points) < args.samples:
            frame = camera.capture_array("main")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = find_checkerboard(gray, pattern_size)
            annotated = frame.copy()
            status = "SHOW CHECKERBOARD"

            if found:
                cv2.drawChessboardCorners(annotated, pattern_size, corners, found)
                now = time.monotonic()
                distinct = is_distinct_pose(
                    corners, image_points, image_diagonal, args.min_movement
                )
                if now - last_capture < args.capture_interval:
                    status = "HOLD..."
                elif not distinct:
                    status = "MOVE / TILT BOARD"
                else:
                    image_points.append(corners.astype(np.float32).copy())
                    object_points.append(object_template.copy())
                    last_capture = now
                    status = "CAPTURED - MOVE BOARD"
                    index = len(image_points)
                    print(f"[Calibration] sample {index}/{args.samples} 수집")
                    if args.save_images:
                        image_directory.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(
                            str(image_directory / f"calibration_{index:02d}.jpg"),
                            frame,
                        )

            lcd_screen = make_capture_screen(
                annotated,
                found,
                len(image_points),
                args.samples,
                status,
            )
            lcd.img_show(prepare_for_pinky_lcd(lcd_screen))

        image_size = (args.width, args.height)
        rms, matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(
            object_points, image_points, image_size, None, None
        )
        view_errors = reprojection_errors(
            object_points,
            image_points,
            rvecs,
            tvecs,
            matrix,
            distortion,
        )
        mean_error = float(np.mean(view_errors))
        save_calibration_yaml(
            args.output,
            image_size,
            matrix,
            distortion,
            rms,
            view_errors,
        )

        print("\n[Calibration] 완료")
        print(f"  RMS error: {rms:.4f} px")
        print(f"  Mean reprojection error: {mean_error:.4f} px")
        print(f"  fx={matrix[0, 0]:.6f}, fy={matrix[1, 1]:.6f}")
        print(f"  cx={matrix[0, 2]:.6f}, cy={matrix[1, 2]:.6f}")
        print(f"  distortion={distortion.reshape(-1).tolist()}")
        print(f"  저장: {args.output.resolve()}")
        if mean_error > 1.0:
            print(
                "[Calibration] 경고: 오차가 큽니다. 보드 크기/코너 수를 확인하고 "
                "더 다양한 자세로 다시 보정하세요."
            )

        result_screen = make_result_screen(rms, mean_error, args.output)
        lcd.img_show(prepare_for_pinky_lcd(result_screen))
        time.sleep(4.0)
    except KeyboardInterrupt:
        print("\n[Calibration] 사용자가 중단했습니다. YAML을 생성하지 않았습니다.")
    except Exception as exc:
        print(f"오류: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    finally:
        if camera is not None:
            try:
                camera.stop()
                camera.close()
            except Exception:
                pass
        if lcd is not None:
            try:
                lcd.clear()
                lcd.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()

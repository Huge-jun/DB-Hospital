"""Unit tests for semantic perception geometry and temporal decisions."""

import math

from pinky_semantic_perception.geometry import ConsecutiveEvidence
from pinky_semantic_perception.geometry import focal_length_from_fov
from pinky_semantic_perception.geometry import nearest_cluster
from pinky_semantic_perception.geometry import obstacle_ring
from pinky_semantic_perception.geometry import pixel_to_bearing
from pinky_semantic_perception.geometry import point_is_on_path
from pinky_semantic_perception.geometry import PresenceLatch
from pinky_semantic_perception.geometry import ranges_in_sector
from pinky_semantic_perception.geometry import ray_fan
from pinky_semantic_perception.geometry import scan_has_path_obstacle

import pytest


def test_pixel_bearing_uses_ros_left_positive_convention():
    """Pixels on image left and right map to ROS bearing signs."""
    focal = focal_length_from_fov(640, math.radians(60.0))

    assert pixel_to_bearing(320.0, focal, 320.0) == pytest.approx(0.0)
    assert pixel_to_bearing(100.0, focal, 320.0) > 0.0
    assert pixel_to_bearing(540.0, focal, 320.0) < 0.0


def test_scan_sector_handles_wrap_around_at_pi():
    """The scan sector remains narrow when it crosses plus/minus pi."""
    ranges = [float('inf')] * 360
    ranges[179] = 0.8
    ranges[181] = 0.9
    ranges[0] = 0.2

    samples = ranges_in_sector(
        ranges,
        0.0,
        math.radians(1.0),
        math.radians(170.0),
        math.radians(-170.0),
        0.05,
        2.5,
    )

    assert [distance for _, distance in samples] == pytest.approx([0.8, 0.9])


def test_nearest_cluster_ignores_background_ranges():
    """Far background samples do not pull an object range backwards."""
    samples = [
        (0.00, 0.81),
        (0.01, 0.80),
        (0.02, 0.82),
        (0.03, 2.00),
        (0.04, 2.10),
        (0.05, 2.20),
        (0.06, 2.30),
        (0.07, 2.40),
    ]

    angle, distance = nearest_cluster(samples)

    assert angle == pytest.approx(0.005, abs=0.01)
    assert distance == pytest.approx(0.805)


def test_path_corridor_distinguishes_on_path_and_off_path_objects():
    """Only nearby objects inside lookahead overlap the current plan."""
    path = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]

    assert point_is_on_path((0.8, 0.20), path, 0.25, 1.5)
    assert not point_is_on_path((0.8, 0.40), path, 0.25, 1.5)
    assert not point_is_on_path((1.8, 0.0), path, 0.25, 1.0)


def test_scan_gate_detects_only_obstacles_inside_path_corridor():
    """Raw lidar points trigger inference only near the current path."""
    path = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
    ranges = [0.8, float('inf'), 0.8]

    assert scan_has_path_obstacle(
        ranges,
        angle_min=0.0,
        angle_increment=math.pi / 4.0,
        range_min=0.05,
        range_max=2.5,
        scan_to_path_x=0.0,
        scan_to_path_y=0.0,
        scan_to_path_yaw=0.0,
        path=path,
        corridor_radius=0.25,
        lookahead_distance=1.5,
    )

    assert not scan_has_path_obstacle(
        ranges[2:],
        angle_min=math.pi / 2.0,
        angle_increment=math.pi / 4.0,
        range_min=0.05,
        range_max=2.5,
        scan_to_path_x=0.0,
        scan_to_path_y=0.0,
        scan_to_path_yaw=0.0,
        path=path,
        corridor_radius=0.25,
        lookahead_distance=1.5,
    )


def test_scan_gate_applies_scan_to_path_transform():
    """The gate accounts for the lidar frame pose in the path frame."""
    path = [(1.0, 0.0), (2.0, 0.0)]

    assert scan_has_path_obstacle(
        [0.5],
        angle_min=0.0,
        angle_increment=1.0,
        range_min=0.05,
        range_max=2.5,
        scan_to_path_x=1.0,
        scan_to_path_y=0.0,
        scan_to_path_yaw=0.0,
        path=path,
        corridor_radius=0.1,
        lookahead_distance=1.0,
    )


def test_person_presence_clears_only_after_the_wait_interval():
    """A person state is held until the configured clear duration."""
    latch = PresenceLatch(clear_after=3.0)

    assert latch.update(True, 10.0)
    assert latch.update(False, 12.9)
    assert not latch.update(False, 13.0)


def test_chair_requires_two_consecutive_frames():
    """A single chair frame is insufficient to change navigation."""
    evidence = ConsecutiveEvidence(required=2)

    assert not evidence.update(True)
    assert evidence.update(True)
    assert not evidence.update(False)


def test_obstacle_ring_contains_center_and_requested_radius():
    """Costmap points include the center and conservative footprint."""
    points = obstacle_ring(1.0, 2.0, 0.2, sample_count=4)

    assert len(points) == 5
    assert points[0] == (1.0, 2.0, 0.0)
    assert points[1] == pytest.approx((1.2, 2.0, 0.0))


def test_clearing_ray_fan_spans_camera_field_of_view():
    """Clearing endpoints cover both edges and center of the camera view."""
    points = ray_fan(-math.pi / 4.0, math.pi / 4.0, 2.0, 3)

    assert len(points) == 3
    assert points[0] == pytest.approx((math.sqrt(2), -math.sqrt(2), 0.0))
    assert points[1] == pytest.approx((2.0, 0.0, 0.0))
    assert points[2] == pytest.approx((math.sqrt(2), math.sqrt(2), 0.0))

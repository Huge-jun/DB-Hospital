"""Pure geometry and temporal helpers used by semantic perception nodes."""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median
from typing import Iterable, Sequence


def normalize_angle(angle: float) -> float:
    """Normalize an angle to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def pixel_to_bearing(pixel_x: float, focal_x: float, center_x: float) -> float:
    """
    Convert an image x coordinate to a ROS bearing.

    Image x grows to the right while a ROS planar bearing grows
    counter-clockwise, so a pixel on the right has a negative bearing.
    """
    if focal_x <= 0.0:
        raise ValueError('focal_x must be positive')
    return -math.atan((float(pixel_x) - float(center_x)) / float(focal_x))


def focal_length_from_fov(image_width: int, horizontal_fov: float) -> float:
    """Calculate focal length in pixels from image width and horizontal FOV."""
    if image_width <= 0:
        raise ValueError('image_width must be positive')
    if not 0.0 < horizontal_fov < math.pi:
        raise ValueError('horizontal_fov must be between zero and pi')
    return image_width / (2.0 * math.tan(horizontal_fov / 2.0))


def angle_in_interval(angle: float, start: float, end: float) -> bool:
    """Return whether angle is in the shortest normalized [start, end] arc."""
    shortest_arc = normalize_angle(end - start)
    midpoint = normalize_angle(start + shortest_arc / 2.0)
    half_width = abs(shortest_arc) / 2.0
    return abs(normalize_angle(angle - midpoint)) <= half_width + 1.0e-12


def ranges_in_sector(
    ranges: Sequence[float],
    angle_min: float,
    angle_increment: float,
    sector_start: float,
    sector_end: float,
    range_min: float,
    range_max: float,
) -> list[tuple[float, float]]:
    """Collect valid ``(angle, range)`` samples inside an angular sector."""
    if angle_increment == 0.0:
        return []
    values: list[tuple[float, float]] = []
    for index, distance in enumerate(ranges):
        if not math.isfinite(distance):
            continue
        if distance < range_min or distance > range_max:
            continue
        angle = angle_min + index * angle_increment
        if angle_in_interval(angle, sector_start, sector_end):
            values.append((normalize_angle(angle), float(distance)))
    return values


def nearest_cluster(
    samples: Sequence[tuple[float, float]],
) -> tuple[float, float] | None:
    """
    Choose a robust point from the nearest range cluster.

    The closest quartile suppresses background points that also fall within a
    wide detection box. The median of that quartile suppresses single scan
    spikes.
    """
    if not samples:
        return None
    ordered = sorted(samples, key=lambda item: item[1])
    cluster_size = max(1, math.ceil(len(ordered) * 0.25))
    cluster = ordered[:cluster_size]
    distance = median(item[1] for item in cluster)
    angles = [item[0] for item in cluster]
    sin_sum = sum(math.sin(value) for value in angles)
    cos_sum = sum(math.cos(value) for value in angles)
    angle = math.atan2(sin_sum, cos_sum)
    return angle, float(distance)


def distance_to_segment(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    """Return the shortest 2D distance from a point to a line segment."""
    px, py = point
    ax, ay = start
    bx, by = end
    dx = bx - ax
    dy = by - ay
    length_sq = dx * dx + dy * dy
    if length_sq == 0.0:
        return math.hypot(px - ax, py - ay)
    projection = ((px - ax) * dx + (py - ay) * dy) / length_sq
    projection = min(1.0, max(0.0, projection))
    closest_x = ax + projection * dx
    closest_y = ay + projection * dy
    return math.hypot(px - closest_x, py - closest_y)


def point_is_on_path(
    point: tuple[float, float],
    path: Sequence[tuple[float, float]],
    corridor_radius: float,
    lookahead_distance: float = 0.0,
) -> bool:
    """
    Check if a point overlaps the remaining path corridor.

    A non-positive ``lookahead_distance`` checks the entire path. Otherwise,
    only segments within the requested cumulative distance are checked.
    """
    if corridor_radius < 0.0 or len(path) < 2:
        return False
    travelled = 0.0
    for start, end in zip(path, path[1:]):
        segment_length = math.dist(start, end)
        checked_end = end
        if lookahead_distance > 0.0:
            remaining = lookahead_distance - travelled
            if remaining <= 0.0:
                break
            if segment_length > remaining and segment_length > 0.0:
                ratio = remaining / segment_length
                checked_end = (
                    start[0] + ratio * (end[0] - start[0]),
                    start[1] + ratio * (end[1] - start[1]),
                )
        if distance_to_segment(point, start, checked_end) <= corridor_radius:
            return True
        travelled += segment_length
    return False


def scan_has_path_obstacle(
    ranges: Sequence[float],
    angle_min: float,
    angle_increment: float,
    range_min: float,
    range_max: float,
    scan_to_path_x: float,
    scan_to_path_y: float,
    scan_to_path_yaw: float,
    path: Sequence[tuple[float, float]],
    corridor_radius: float,
    lookahead_distance: float,
    sample_stride: int = 1,
) -> bool:
    """Return whether a valid scan point overlaps the planned-path corridor."""
    if sample_stride <= 0:
        raise ValueError('sample_stride must be positive')
    if angle_increment == 0.0 or range_max <= range_min or len(path) < 2:
        return False

    cos_yaw = math.cos(scan_to_path_yaw)
    sin_yaw = math.sin(scan_to_path_yaw)
    for index in range(0, len(ranges), sample_stride):
        distance = ranges[index]
        if not math.isfinite(distance):
            continue
        if distance < range_min or distance > range_max:
            continue
        angle = angle_min + index * angle_increment
        scan_x = distance * math.cos(angle)
        scan_y = distance * math.sin(angle)
        path_x = scan_to_path_x + cos_yaw * scan_x - sin_yaw * scan_y
        path_y = scan_to_path_y + sin_yaw * scan_x + cos_yaw * scan_y
        if point_is_on_path(
            (path_x, path_y),
            path,
            corridor_radius,
            lookahead_distance,
        ):
            return True
    return False


def obstacle_ring(
    center_x: float,
    center_y: float,
    radius: float,
    sample_count: int = 12,
) -> list[tuple[float, float, float]]:
    """Create a center point and circular semantic-obstacle footprint."""
    points = [(float(center_x), float(center_y), 0.0)]
    if radius <= 0.0 or sample_count <= 0:
        return points
    for index in range(sample_count):
        angle = 2.0 * math.pi * index / sample_count
        points.append(
            (
                center_x + radius * math.cos(angle),
                center_y + radius * math.sin(angle),
                0.0,
            )
        )
    return points


def ray_fan(
    minimum_bearing: float,
    maximum_bearing: float,
    distance: float,
    sample_count: int = 15,
) -> list[tuple[float, float, float]]:
    """Create clearing-ray endpoints over a planar angular field of view."""
    if distance <= 0.0 or sample_count <= 0:
        return []
    if sample_count == 1:
        bearings = [(minimum_bearing + maximum_bearing) / 2.0]
    else:
        step = (maximum_bearing - minimum_bearing) / (sample_count - 1)
        bearings = [
            minimum_bearing + index * step for index in range(sample_count)
        ]
    return [
        (
            distance * math.cos(bearing),
            distance * math.sin(bearing),
            0.0,
        )
        for bearing in bearings
    ]


@dataclass
class PresenceLatch:
    """Latch positive evidence until a configurable clear interval elapses."""

    clear_after: float
    active: bool = False
    last_seen: float | None = None

    def update(self, present: bool, now: float) -> bool:
        """Update the latch and return its current state."""
        if present:
            self.active = True
            self.last_seen = now
        elif (
            self.active
            and self.last_seen is not None
            and now - self.last_seen >= self.clear_after
        ):
            self.active = False
        return self.active


@dataclass
class ConsecutiveEvidence:
    """Require a number of consecutive positive samples."""

    required: int
    count: int = 0

    def update(self, present: bool) -> bool:
        """Update the counter and return whether evidence is confirmed."""
        if present:
            self.count += 1
        else:
            self.count = 0
        return self.count >= max(1, self.required)


def flatten_points(groups: Iterable[Iterable[tuple[float, float, float]]]):
    """Flatten point groups without importing numpy in the geometry module."""
    return [point for group in groups for point in group]

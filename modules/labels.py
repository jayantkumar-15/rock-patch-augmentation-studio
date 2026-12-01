"""Parsing, validation, and geometric transforms for YOLO segmentation labels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class PolygonLabel:
    class_id: int
    points: tuple[tuple[float, float], ...]


def parse_label_text(text: str, class_count: int | None = None) -> list[PolygonLabel]:
    """Parse normalized YOLO segmentation rows and reject malformed polygons."""
    polygons: list[PolygonLabel] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        try:
            class_value = float(parts[0])
            if not math.isfinite(class_value) or not class_value.is_integer():
                raise ValueError
            class_id = int(class_value)
            coordinates = [float(value) for value in parts[1:]]
        except (ValueError, IndexError) as exc:
            raise ValueError(f"Line {line_number}: expected an integer class ID and numeric coordinates.") from exc

        if class_id < 0 or (class_count is not None and class_id >= class_count):
            raise ValueError(f"Line {line_number}: class ID {class_id} is outside the configured class range.")
        if len(coordinates) < 6 or len(coordinates) % 2:
            raise ValueError(f"Line {line_number}: a polygon needs at least three x/y coordinate pairs.")
        if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in coordinates):
            raise ValueError(f"Line {line_number}: normalized coordinates must be finite values from 0 to 1.")

        points = tuple(zip(coordinates[::2], coordinates[1::2]))
        polygons.append(PolygonLabel(class_id=class_id, points=points))
    return polygons


def format_label_text(polygons: Iterable[PolygonLabel]) -> str:
    """Serialize labels in YOLO segmentation format."""
    rows = []
    for polygon in polygons:
        coordinates = " ".join(
            f"{coordinate:.8f}".rstrip("0").rstrip(".")
            for point in polygon.points
            for coordinate in point
        )
        rows.append(f"{polygon.class_id} {coordinates}")
    return "\n".join(rows) + ("\n" if rows else "")


def transform_polygons(
    polygons: Iterable[PolygonLabel], transform: str
) -> list[PolygonLabel]:
    """Apply a normalized-coordinate image transform to every polygon vertex."""
    transformations = {
        "horizontal_flip": lambda x, y: (1.0 - x, y),
        "vertical_flip": lambda x, y: (x, 1.0 - y),
        "rotate_90": lambda x, y: (y, 1.0 - x),
        "rotate_180": lambda x, y: (1.0 - x, 1.0 - y),
    }
    if transform not in transformations:
        raise ValueError(f"Unsupported geometric transform: {transform}")
    apply_transform = transformations[transform]
    return [
        PolygonLabel(
            class_id=polygon.class_id,
            points=tuple(apply_transform(x, y) for x, y in polygon.points),
        )
        for polygon in polygons
    ]

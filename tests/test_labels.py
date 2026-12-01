import pytest

from modules.labels import PolygonLabel, parse_label_text, transform_polygons


POLYGON = [PolygonLabel(2, ((0.1, 0.2), (0.8, 0.2), (0.5, 0.9)))]


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("horizontal_flip", ((0.9, 0.2), (0.2, 0.2), (0.5, 0.9))),
        ("vertical_flip", ((0.1, 0.8), (0.8, 0.8), (0.5, 0.1))),
        ("rotate_90", ((0.2, 0.9), (0.2, 0.2), (0.9, 0.5))),
        ("rotate_180", ((0.9, 0.8), (0.2, 0.8), (0.5, 0.1))),
    ],
)
def test_polygon_transform_preserves_class_and_transforms_vertices(operation, expected):
    transformed = transform_polygons(POLYGON, operation)
    assert transformed[0].class_id == 2
    actual_coordinates = [coordinate for point in transformed[0].points for coordinate in point]
    expected_coordinates = [coordinate for point in expected for coordinate in point]
    assert actual_coordinates == pytest.approx(expected_coordinates)


def test_parse_label_rejects_out_of_range_coordinates_and_class_ids():
    with pytest.raises(ValueError, match="coordinates must"):
        parse_label_text("0 0 0 1.2 0 1 1")
    with pytest.raises(ValueError, match="class ID"):
        parse_label_text("2 0 0 1 0 1 1", class_count=2)


def test_parse_label_requires_at_least_three_points():
    with pytest.raises(ValueError, match="at least three"):
        parse_label_text("0 0.1 0.2 0.8 0.2")

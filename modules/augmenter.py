"""Image and polygon augmentation operations."""

from __future__ import annotations

from PIL import Image, ImageEnhance, ImageOps

from modules.labels import PolygonLabel, transform_polygons


GEOMETRIC_TRANSFORMS = {
    "horizontal_flip": "Horizontal flip",
    "vertical_flip": "Vertical flip",
    "rotate_90": "Rotate 90° counter-clockwise",
    "rotate_180": "Rotate 180°",
}
PHOTOMETRIC_TRANSFORMS = {
    "brightness": "Mild brightness",
    "contrast": "Mild contrast",
}


def augment_image(
    image: Image.Image,
    polygons: list[PolygonLabel],
    operation: str,
    brightness_factor: float = 1.08,
    contrast_factor: float = 1.08,
) -> tuple[Image.Image, list[PolygonLabel]]:
    """Return one augmented image and its corresponding polygons."""
    if operation == "horizontal_flip":
        return ImageOps.mirror(image), transform_polygons(polygons, operation)
    if operation == "vertical_flip":
        return ImageOps.flip(image), transform_polygons(polygons, operation)
    if operation == "rotate_90":
        return image.transpose(Image.Transpose.ROTATE_90), transform_polygons(polygons, operation)
    if operation == "rotate_180":
        return image.transpose(Image.Transpose.ROTATE_180), transform_polygons(polygons, operation)
    if operation == "brightness":
        return ImageEnhance.Brightness(image).enhance(brightness_factor), list(polygons)
    if operation == "contrast":
        return ImageEnhance.Contrast(image).enhance(contrast_factor), list(polygons)
    raise ValueError(f"Unsupported augmentation operation: {operation}")

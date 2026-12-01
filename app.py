"""Streamlit interface for local YOLOv8 segmentation dataset augmentation."""

from __future__ import annotations

import streamlit as st
from PIL import ImageDraw

from modules.augmenter import GEOMETRIC_TRANSFORMS, PHOTOMETRIC_TRANSFORMS, augment_image
from modules.dataset import DatasetError, augment_dataset, inspect_zip
from modules.labels import PolygonLabel

st.set_page_config(page_title="Rock Patch Augmentation Studio", page_icon="🪨", layout="wide")
st.title("Rock Patch Dataset Augmentation Studio")
st.caption("Augment Roboflow YOLOv8 segmentation datasets locally. Validation and test splits stay unchanged.")


def draw_polygons(image, polygons: list[PolygonLabel]):
    preview = image.copy().convert("RGB")
    draw = ImageDraw.Draw(preview)
    width, height = preview.size
    for polygon in polygons:
        points = [(round(x * width), round(y * height)) for x, y in polygon.points]
        if len(points) >= 3:
            draw.polygon(points, outline="#ff3b30", width=max(2, width // 400))
    return preview


upload = st.file_uploader("Upload a Roboflow YOLOv8 Segmentation dataset ZIP", type=["zip"])
if upload is not None:
    archive_bytes = upload.getvalue()
    try:
        report = inspect_zip(archive_bytes)
    except DatasetError as exc:
        st.error(str(exc))
        st.stop()

    left, right = st.columns(2)
    left.metric("Valid training image/label pairs", report["image_count"])
    right.metric("Classes", report["class_count"] if report["class_count"] is not None else "Not declared")
    if report["issues"]:
        st.warning(f"Found {len(report['issues'])} validation issue(s). Export is disabled until fixed.")
        with st.expander("Validation details"):
            for issue in report["issues"]:
                st.write(f"- {issue}")
    else:
        st.success("Dataset labels and training image pairs passed validation.")

    operation_labels = {**GEOMETRIC_TRANSFORMS, **PHOTOMETRIC_TRANSFORMS}
    selected_labels = st.multiselect(
        "Training augmentations",
        options=list(operation_labels.values()),
        default=[GEOMETRIC_TRANSFORMS["horizontal_flip"], GEOMETRIC_TRANSFORMS["rotate_90"]],
    )
    label_to_operation = {label: operation for operation, label in operation_labels.items()}
    operations = [label_to_operation[label] for label in selected_labels]
    brightness_factor = st.slider("Brightness factor", 0.90, 1.10, 1.05, 0.01)
    contrast_factor = st.slider("Contrast factor", 0.90, 1.10, 1.05, 0.01)

    if report["preview"] and operations:
        original_image, original_polygons = report["preview"]
        try:
            augmented_image, augmented_polygons = augment_image(
                original_image,
                original_polygons,
                operations[0],
                brightness_factor=brightness_factor,
                contrast_factor=contrast_factor,
            )
            preview_left, preview_right = st.columns(2)
            preview_left.image(draw_polygons(original_image, original_polygons), caption="Original")
            preview_right.image(draw_polygons(augmented_image, augmented_polygons), caption=operation_labels[operations[0]])
        except ValueError as exc:
            st.error(f"Preview failed: {exc}")

    if st.button("Augment training split and build ZIP", type="primary", disabled=bool(report["issues"]) or not operations):
        with st.spinner("Augmenting training images and packaging the dataset..."):
            try:
                result_zip = augment_dataset(
                    archive_bytes,
                    operations,
                    brightness_factor=brightness_factor,
                    contrast_factor=contrast_factor,
                )
            except DatasetError as exc:
                st.error(str(exc))
            else:
                st.success("Dataset export is ready.")
                st.download_button(
                    "Download augmented dataset",
                    data=result_zip,
                    file_name="rock_patch_augmented_dataset.zip",
                    mime="application/zip",
                )

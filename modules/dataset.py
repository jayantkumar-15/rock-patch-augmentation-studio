"""Safe loading, validation, augmentation, and export of Roboflow YOLO datasets."""

from __future__ import annotations

import io
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from pathlib import PureWindowsPath
from typing import Any

import yaml
from PIL import Image

from modules.augmenter import augment_image
from modules.labels import PolygonLabel, format_label_text, parse_label_text

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MAX_ARCHIVE_FILES = 200_000
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 20 * 1024**3


class DatasetError(ValueError):
    """Raised when an uploaded dataset is invalid or unsupported."""


def _safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    members = archive.infolist()
    if len(members) > MAX_ARCHIVE_FILES:
        raise DatasetError(f"Archive contains too many entries (limit {MAX_ARCHIVE_FILES:,}).")
    total_size = sum(member.file_size for member in members)
    if total_size > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
        raise DatasetError("Archive exceeds the 20 GiB uncompressed size limit.")

    for member in members:
        name = member.filename
        path = PurePosixPath(name)
        if (
            not name
            or path.is_absolute()
            or PureWindowsPath(name).drive
            or ".." in path.parts
            or "\\" in name
            or "\x00" in name
        ):
            raise DatasetError(f"Unsafe path in ZIP archive: {name!r}")
        if member.external_attr >> 16 & 0o170000 == 0o120000:
            raise DatasetError(f"Symbolic links are not supported: {name!r}")
        target = destination.joinpath(*path.parts)
        if member.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


def _load_yaml(yaml_path: Path) -> dict[str, Any]:
    try:
        with yaml_path.open("r", encoding="utf-8") as source:
            config = yaml.safe_load(source)
    except (OSError, yaml.YAMLError) as exc:
        raise DatasetError(f"Could not read {yaml_path.name}: {exc}") from exc
    if not isinstance(config, dict):
        raise DatasetError(f"{yaml_path.name} must contain a YAML mapping.")
    return config


def _class_count(config: dict[str, Any]) -> int | None:
    names = config.get("names")
    if isinstance(names, dict):
        ids = sorted(names)
        if ids and ids != list(range(len(ids))):
            raise DatasetError("Class names in data.yaml must use consecutive IDs starting at 0.")
        return len(names)
    if isinstance(names, list):
        return len(names)
    count = config.get("nc")
    return count if isinstance(count, int) and count >= 0 else None


def _find_yaml(root: Path) -> Path:
    candidates = sorted(root.rglob("data.yaml")) + sorted(root.rglob("data.yml"))
    if not candidates:
        raise DatasetError("No data.yaml or data.yml was found in the ZIP archive.")
    if len(candidates) > 1:
        top_level = [path for path in candidates if path.parent == root]
        if len(top_level) == 1:
            return top_level[0]
        raise DatasetError("The archive contains multiple dataset YAML files; keep only the intended data.yaml.")
    return candidates[0]


def _find_training_directories(dataset_root: Path) -> tuple[Path, Path]:
    image_dirs = [
        path for path in dataset_root.rglob("*")
        if path.is_dir() and path.name.lower() == "train" and path.parent.name.lower() == "images"
    ]
    for image_dir in sorted(image_dirs):
        labels_dir = image_dir.parent.parent / "labels" / image_dir.name
        if labels_dir.is_dir():
            return image_dir, labels_dir
    raise DatasetError("Could not find matching images/train and labels/train directories.")


def _image_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def validate_dataset(dataset_root: Path, config: dict[str, Any]) -> tuple[list[tuple[Path, Path, list[PolygonLabel]]], list[str]]:
    """Check training image/label pairs and all discovered label text files."""
    class_count = _class_count(config)
    image_dir, labels_dir = _find_training_directories(dataset_root)
    issues: list[str] = []
    samples: list[tuple[Path, Path, list[PolygonLabel]]] = []
    images = _image_files(image_dir)
    if not images:
        issues.append("The training images directory contains no supported images.")

    for image_path in images:
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            issues.append(f"Missing training label: {label_path.relative_to(dataset_root)}")
            continue
        try:
            polygons = parse_label_text(label_path.read_text(encoding="utf-8"), class_count)
            with Image.open(image_path) as image:
                image.verify()
            samples.append((image_path, label_path, polygons))
        except (OSError, UnicodeError, ValueError) as exc:
            issues.append(f"{image_path.relative_to(dataset_root)}: {exc}")

    for label_path in sorted((dataset_root / "labels").rglob("*.txt")):
        try:
            parse_label_text(label_path.read_text(encoding="utf-8"), class_count)
        except (OSError, UnicodeError, ValueError) as exc:
            issues.append(f"{label_path.relative_to(dataset_root)}: {exc}")
    return samples, issues


def inspect_zip(uploaded_zip: bytes) -> dict[str, Any]:
    """Validate an archive and return summary and preview data."""
    with tempfile.TemporaryDirectory(prefix="rock_dataset_") as temporary:
        root = Path(temporary)
        try:
            with zipfile.ZipFile(io.BytesIO(uploaded_zip)) as archive:
                _safe_extract(archive, root)
        except (zipfile.BadZipFile, OSError) as exc:
            raise DatasetError(f"Could not open dataset ZIP: {exc}") from exc
        yaml_path = _find_yaml(root)
        config = _load_yaml(yaml_path)
        dataset_root = yaml_path.parent
        samples, issues = validate_dataset(dataset_root, config)
        preview = None
        if samples:
            image_path, _, polygons = samples[0]
            with Image.open(image_path) as image:
                preview = (image.copy().convert("RGB"), polygons)
        return {
            "image_count": len(samples),
            "class_count": _class_count(config),
            "class_names": config.get("names", []),
            "issues": issues,
            "preview": preview,
        }


def augment_dataset(
    uploaded_zip: bytes,
    operations: list[str],
    brightness_factor: float = 1.08,
    contrast_factor: float = 1.08,
) -> bytes:
    """Copy a dataset, augment its training split, and return a ZIP archive."""
    if not operations:
        raise DatasetError("Select at least one augmentation operation.")
    with tempfile.TemporaryDirectory(prefix="rock_dataset_") as temporary:
        base = Path(temporary)
        source_root = base / "source"
        output_root = base / "output"
        source_root.mkdir()
        try:
            with zipfile.ZipFile(io.BytesIO(uploaded_zip)) as archive:
                _safe_extract(archive, source_root)
        except (zipfile.BadZipFile, OSError) as exc:
            raise DatasetError(f"Could not open dataset ZIP: {exc}") from exc

        yaml_path = _find_yaml(source_root)
        config = _load_yaml(yaml_path)
        dataset_root = yaml_path.parent
        samples, issues = validate_dataset(dataset_root, config)
        if issues:
            raise DatasetError("Dataset validation failed:\n" + "\n".join(issues[:20]))
        if not samples:
            raise DatasetError("No valid training image/label pairs were found.")

        shutil.copytree(source_root, output_root)
        relative_yaml = yaml_path.relative_to(source_root)
        output_dataset_root = output_root / relative_yaml.parent
        image_dir, labels_dir = _find_training_directories(output_dataset_root)

        for image_path, label_path, polygons in samples:
            relative_image = image_path.relative_to(dataset_root)
            relative_label = label_path.relative_to(dataset_root)
            for index, operation in enumerate(operations, start=1):
                try:
                    with Image.open(image_path) as source_image:
                        augmented, updated_polygons = augment_image(
                            source_image.convert("RGB"), polygons, operation,
                            brightness_factor=brightness_factor,
                            contrast_factor=contrast_factor,
                        )
                except (OSError, ValueError) as exc:
                    raise DatasetError(f"Could not augment {image_path.name}: {exc}") from exc
                stem = f"{image_path.stem}_aug_{index}_{operation}"
                output_image = image_dir / f"{stem}{image_path.suffix.lower()}"
                output_label = labels_dir / f"{stem}.txt"
                augmented.save(output_image)
                output_label.write_text(format_label_text(updated_polygons), encoding="utf-8")

        archive_buffer = io.BytesIO()
        with zipfile.ZipFile(archive_buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(output_root.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(output_root).as_posix())
        return archive_buffer.getvalue()

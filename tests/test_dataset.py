import io
import zipfile

from PIL import Image
import pytest

from modules.dataset import DatasetError, augment_dataset, inspect_zip


def make_dataset_zip():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("data.yaml", "train: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames: [rock]\n")
        for split in ("train", "val", "test"):
            image_buffer = io.BytesIO()
            Image.new("RGB", (8, 6), color=(100, 120, 140)).save(image_buffer, format="PNG")
            archive.writestr(f"images/{split}/{split}_1.png", image_buffer.getvalue())
            archive.writestr(f"labels/{split}/{split}_1.txt", "0 0.1 0.2 0.8 0.2 0.5 0.9\n")
    return buffer.getvalue()


def test_inspect_validates_training_dataset_and_returns_preview():
    report = inspect_zip(make_dataset_zip())
    assert report["image_count"] == 1
    assert report["issues"] == []
    assert report["preview"] is not None


def test_export_augments_training_only_and_keeps_other_splits_unchanged():
    source = make_dataset_zip()
    result = augment_dataset(source, ["horizontal_flip"])
    with zipfile.ZipFile(io.BytesIO(source)) as original, zipfile.ZipFile(io.BytesIO(result)) as output:
        assert output.read("images/val/val_1.png") == original.read("images/val/val_1.png")
        assert output.read("labels/test/test_1.txt") == original.read("labels/test/test_1.txt")
        assert "images/train/train_1_aug_1_horizontal_flip.png" in output.namelist()
        assert "labels/train/train_1_aug_1_horizontal_flip.txt" in output.namelist()


def test_inspect_rejects_archive_path_traversal():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("../outside.txt", "not allowed")
    with pytest.raises(DatasetError, match="Unsafe path"):
        inspect_zip(buffer.getvalue())

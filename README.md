# Rock Patch Dataset Augmentation Studio

A free, local Streamlit app for validating and augmenting Roboflow YOLOv8 segmentation datasets. Images and labels stay on your machine; the app does not call paid or hosted APIs.

## Requirements

- Python 3.10 or newer
- The packages listed in `requirements.txt`

## Run

From this project folder, activate the existing virtual environment if desired, then run:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit and upload a dataset ZIP containing a `data.yaml` (or `data.yml`) and the conventional `images/train` and `labels/train` folders. Validation and test files should use matching `images/val`, `labels/val`, `images/test`, and `labels/test` folders.

## What it does

- Validates normalized YOLO segmentation rows, class IDs, coordinates, image files, and training image/label pairs.
- Displays an original and augmented image preview with polygon outlines.
- Creates one augmented copy per selected operation for training images only: horizontal/vertical flips, 90°/180° rotations, or mild brightness/contrast changes.
- Applies matching mathematical transforms to polygon vertices and preserves class IDs.
- Copies validation, test, and other source files unchanged into the exported ZIP.
- Rejects unsafe ZIP paths and symbolic links during local extraction.

The app stops export if validation finds malformed labels or missing training labels. Every training image must have a matching `.txt` file.

## Tests

```powershell
python -m pytest
```

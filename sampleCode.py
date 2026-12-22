"""
Object Detection Dataset Cleaner, Class Unifier & Visualizer (Generic Template)
===============================================================================
A reusable boilerplate script for preparing object detection datasets for YOLO:
  1. Filter out unwanted classes (keep only target class IDs).
  2. Drop images that do not contain any valid target objects (optional).
  3. Convert bounding boxes from any common format (yolo, xyxy, xywh) and clamp
     them safely within image boundaries.
  4. Remap all kept annotations to a single unified class ID (default: 0).
  5. Export a clean YOLO dataset and/or visualized images for quality inspection.

How to adapt this template to ANY dataset:
  - For standard YOLO datasets: only edit the CONFIGURATION section below.
  - For custom formats (COCO JSON, Pascal VOC XML, CSV, MAT, custom TXT, etc.):
    replace the `load_annotations()` function so it yields (image_path, boxes).

Requirements:
  pip install opencv-python
"""

from collections import Counter
from pathlib import Path
import shutil
from typing import Iterator, List, Optional, Set, Tuple

import cv2


# =============================================================================
# 1. CONFIGURATION (Edit this section for your dataset)
# =============================================================================

# Input dataset paths (used by the default YOLO loader)
IMAGES_DIR = Path("./path/to/dataset/images")
LABELS_DIR = Path("./path/to/dataset/labels")

# Output root directory (creates /images, /labels, and /visualized inside it)
OUTPUT_DIR = Path("./path/to/cleaned_dataset")

# Class filtering & unification
# - Set KEEP_CLASS_IDS = {0} or {9} to keep only specific source class IDs.
# - Set KEEP_CLASS_IDS = None to keep ALL classes and remap them to TARGET_CLASS_ID.
KEEP_CLASS_IDS: Optional[Set[int]] = None
TARGET_CLASS_ID: int = 0

# Coordinate format yielded by `load_annotations()`:
#   - "yolo" : normalized (x_center, y_center, width, height) in [0.0, 1.0]
#   - "xyxy" : absolute pixels (xmin, ymin, xmax, ymax)
#   - "xywh" : absolute pixels (xmin, ymin, width, height)
INPUT_BOX_FORMAT: str = "yolo"

# Cleaning & output controls
DROP_EMPTY_IMAGES: bool = True       # True = remove images with no target objects
EXPORT_CLEAN_YOLO: bool = True       # Save cleaned images + unified YOLO .txt labels
SAVE_VISUALIZATIONS: bool = True     # Save images with drawn boxes for manual QA
DRAW_CLASS_TEXT: bool = True         # Show class ID text above each drawn box
MIN_BOX_SIZE_PX: int = 2             # Discard degenerate boxes smaller than this (px)
FILENAME_PREFIX: str = ""            # Optional prefix (e.g., "ds01_") to avoid name clashes when merging datasets
MAX_SAMPLES: int = 0                 # 0 = process all; set e.g. 50 for a quick sanity check

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# =============================================================================
# 2. DATA LOADER (Customize ONLY this function for non-YOLO dataset formats)
# =============================================================================

# Standard annotation tuple returned per object: (class_id, coord1, coord2, coord3, coord4)
RawAnnotation = Tuple[int, float, float, float, float]


def load_annotations() -> Iterator[Tuple[Path, List[RawAnnotation]]]:
    """
    Yield (image_path, annotations) for every image in the dataset.

    Default implementation reads a standard YOLO directory structure:
        IMAGES_DIR/<name>.<ext>
        LABELS_DIR/<name>.txt  ->  "<class_id> <cx> <cy> <w> <h>"

    To adapt for another format (JSON, XML, CSV, MAT, custom TXT, etc.):
        1. Set INPUT_BOX_FORMAT above to "xyxy", "xywh", or "yolo".
        2. Replace the loop below so it yields (Path(image_path), annotations),
           where each item in `annotations` is (class_id, c1, c2, c3, c4).
    """
    if not IMAGES_DIR.is_dir():
        raise FileNotFoundError(f"Images directory not found: {IMAGES_DIR}")

    image_paths = sorted(
        p for p in IMAGES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    for img_path in image_paths:
        label_path = LABELS_DIR / f"{img_path.stem}.txt"
        annotations: List[RawAnnotation] = []

        if label_path.is_file():
            with label_path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    try:
                        cls_id = int(float(parts[0]))
                        c1, c2, c3, c4 = map(float, parts[1:5])
                        annotations.append((cls_id, c1, c2, c3, c4))
                    except ValueError:
                        continue

        yield img_path, annotations


# =============================================================================
# 3. UNIVERSAL CORE PIPELINE (Usually no changes needed below this line)
# =============================================================================

def to_clamped_xyxy(
    coords: Tuple[float, float, float, float],
    box_format: str,
    img_w: int,
    img_h: int,
) -> Optional[Tuple[float, float, float, float]]:
    """Convert any supported box format to clamped pixel (x1, y1, x2, y2)."""
    c1, c2, c3, c4 = coords

    if box_format == "yolo":
        x1 = (c1 - c3 / 2.0) * img_w
        y1 = (c2 - c4 / 2.0) * img_h
        x2 = (c1 + c3 / 2.0) * img_w
        y2 = (c2 + c4 / 2.0) * img_h
    elif box_format == "xywh":
        x1, y1, x2, y2 = c1, c2, c1 + c3, c2 + c4
    elif box_format == "xyxy":
        x1, y1, x2, y2 = c1, c2, c3, c4
    else:
        raise ValueError(f"Unsupported INPUT_BOX_FORMAT: '{box_format}'")

    # Clamp coordinates to image bounds
    x1 = max(0.0, min(x1, float(img_w)))
    y1 = max(0.0, min(y1, float(img_h)))
    x2 = max(0.0, min(x2, float(img_w)))
    y2 = max(0.0, min(y2, float(img_h)))

    if (x2 - x1) < MIN_BOX_SIZE_PX or (y2 - y1) < MIN_BOX_SIZE_PX:
        return None

    return (x1, y1, x2, y2)


def xyxy_to_yolo_line(
    box: Tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    class_id: int,
) -> str:
    """Format pixel (x1, y1, x2, y2) as a normalized YOLO annotation line."""
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) / 2.0) / img_w
    cy = ((y1 + y2) / 2.0) / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def draw_bounding_boxes(
    image,
    boxes_xyxy: List[Tuple[float, float, float, float]],
    class_id: int,
):
    """Return a copy of the image with green bounding boxes drawn."""
    vis = image.copy()
    h, w = vis.shape[:2]

    for x1, y1, x2, y2 in boxes_xyxy:
        pt1 = (min(int(round(x1)), w - 1), min(int(round(y1)), h - 1))
        pt2 = (min(int(round(x2)), w - 1), min(int(round(y2)), h - 1))
        cv2.rectangle(vis, pt1, pt2, (0, 255, 0), 2)

        if DRAW_CLASS_TEXT:
            cv2.putText(
                vis,
                f"Class: {class_id}",
                (pt1[0], max(pt1[1] - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )
    return vis


def run() -> None:
    if not EXPORT_CLEAN_YOLO and not SAVE_VISUALIZATIONS:
        raise ValueError("Enable at least one of EXPORT_CLEAN_YOLO or SAVE_VISUALIZATIONS.")

    out_images_dir = OUTPUT_DIR / "images"
    out_labels_dir = OUTPUT_DIR / "labels"
    out_vis_dir = OUTPUT_DIR / "visualized"

    if EXPORT_CLEAN_YOLO:
        out_images_dir.mkdir(parents=True, exist_ok=True)
        out_labels_dir.mkdir(parents=True, exist_ok=True)
    if SAVE_VISUALIZATIONS:
        out_vis_dir.mkdir(parents=True, exist_ok=True)

    stats: Counter = Counter()

    for idx, (img_path, raw_annotations) in enumerate(load_annotations(), start=1):
        if MAX_SAMPLES > 0 and idx > MAX_SAMPLES:
            break

        stats["scanned_images"] += 1

        # Step 1: Filter out non-target classes
        filtered_coords = [
            (c1, c2, c3, c4)
            for (cls_id, c1, c2, c3, c4) in raw_annotations
            if KEEP_CLASS_IDS is None or cls_id in KEEP_CLASS_IDS
        ]
        stats["dropped_non_target_boxes"] += len(raw_annotations) - len(filtered_coords)

        if not filtered_coords and DROP_EMPTY_IMAGES:
            stats["skipped_no_target_objects"] += 1
            continue

        # Step 2: Load image and validate/clamp bounding boxes
        if not img_path.is_file():
            stats["skipped_missing_image"] += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            stats["skipped_unreadable_image"] += 1
            continue

        img_h, img_w = img.shape[:2]
        valid_boxes: List[Tuple[float, float, float, float]] = []

        for coords in filtered_coords:
            box = to_clamped_xyxy(coords, INPUT_BOX_FORMAT, img_w, img_h)
            if box is not None:
                valid_boxes.append(box)
            else:
                stats["dropped_invalid_boxes"] += 1

        if not valid_boxes and DROP_EMPTY_IMAGES:
            stats["skipped_no_valid_boxes"] += 1
            continue

        out_stem = f"{FILENAME_PREFIX}{img_path.stem}"
        out_ext = img_path.suffix

        # Step 3: Export cleaned image + unified YOLO label (class remapped to TARGET_CLASS_ID)
        if EXPORT_CLEAN_YOLO:
            yolo_lines = [
                xyxy_to_yolo_line(box, img_w, img_h, TARGET_CLASS_ID)
                for box in valid_boxes
            ]
            shutil.copy2(img_path, out_images_dir / f"{out_stem}{out_ext}")
            label_text = ("\n".join(yolo_lines) + "\n") if yolo_lines else ""
            (out_labels_dir / f"{out_stem}.txt").write_text(label_text, encoding="utf-8")

        # Step 4: Save visual verification image
        if SAVE_VISUALIZATIONS:
            vis_img = draw_bounding_boxes(img, valid_boxes, TARGET_CLASS_ID)
            cv2.imwrite(str(out_vis_dir / f"{out_stem}{out_ext}"), vis_img)

        stats["saved_images"] += 1
        stats["saved_boxes"] += len(valid_boxes)

        if stats["saved_images"] % 500 == 0:
            print(f"[INFO] Saved {stats['saved_images']} images ({stats['saved_boxes']} boxes)...")

    # Final summary report
    print("\n" + "=" * 52)
    print(f"DONE | Output: {OUTPUT_DIR.resolve()}")
    print("-" * 52)
    for key, value in stats.items():
        print(f"  {key:<30s}: {value}")
    print("=" * 52)


if __name__ == "__main__":
    run()

"""
Utility to convert YOLO-format annotations into the COCO JSON format expected by
the DEIMv2 training pipeline. It assumes a dataset layout such as:

dataset_root/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/

Each `.txt` label file should share the stem of its corresponding image and use
standard YOLO normalized coordinates: `<class_id> <xc> <yc> <w> <h>`.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from PIL import Image

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert YOLO annotations (PNG/JPG images + txt labels) into COCO json files."
    )
    parser.add_argument(
        "--dataset-root",
        required=True,
        type=Path,
        help="Root directory containing split folders such as train/val/test.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to store COCO json files. Defaults to <dataset_root>/annotations.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=("train", "val", "test"),
        help="Dataset splits to convert (each must contain images/ and labels/ folders).",
    )
    parser.add_argument(
        "--names-file",
        type=Path,
        default=None,
        help="Optional path to a YOLO data.yaml or a plain text file containing class names per line.",
    )
    parser.add_argument(
        "--image-folder-name",
        type=str,
        default="images",
        help="Folder name under each split that stores the images (default: images).",
    )
    parser.add_argument(
        "--label-folder-name",
        type=str,
        default="labels",
        help="Folder name under each split that stores YOLO txt labels (default: labels).",
    )
    parser.add_argument(
        "--image-exts",
        nargs="+",
        default=(".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"),
        help="Image extensions (case-insensitive) to include.",
    )
    parser.add_argument(
        "--skip-missing-labels",
        action="store_true",
        help="Skip warnings when a label file is missing for an image.",
    )
    parser.add_argument(
        "--allow-missing-splits",
        action="store_true",
        help="Continue even if a requested split folder does not exist.",
    )
    return parser.parse_args()


def load_class_names(names_path: Optional[Path]) -> Optional[List[str]]:
    if names_path is None:
        return None
    if not names_path.exists():
        raise FileNotFoundError(f"names file not found: {names_path}")

    if names_path.suffix.lower() in {".yaml", ".yml"}:
        if yaml is None:  # pragma: no cover
            raise ImportError("PyYAML is required to parse YAML files.")
        with names_path.open("r") as f:
            data = yaml.safe_load(f)
        names = data.get("names")
        if isinstance(names, dict):
            return [names[key] for key in sorted(names)]
        if isinstance(names, (list, tuple)):
            return [str(name) for name in names]
        raise ValueError(f"'names' field in {names_path} must be a list or dict, got {type(names)}")

    with names_path.open("r") as f:
        return [line.strip() for line in f if line.strip()]


def _image_files(image_dir: Path, allowed_exts: Sequence[str]) -> List[Path]:
    allowed = {ext.lower() for ext in allowed_exts}
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")
    return sorted([p for p in image_dir.rglob("*") if p.suffix.lower() in allowed])


def _parse_label_file(
    label_file: Path,
    image_width: int,
    image_height: int,
    image_id: int,
    next_annotation_id: int,
    class_ids: Set[int],
) -> Tuple[List[Dict], int]:
    annotations: List[Dict] = []
    if not label_file.exists():
        return annotations, next_annotation_id

    with label_file.open("r") as f:
        lines = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]

    for line in lines:
        parts = line.split()
        if len(parts) < 5:
            logging.warning("Skipping malformed label in %s: %s", label_file, line)
            continue

        try:
            class_id = int(float(parts[0]))
            bbox_vals = list(map(float, parts[1:5]))
        except ValueError:
            logging.warning("Unable to parse label in %s: %s", label_file, line)
            continue

        xc, yc, bw, bh = bbox_vals
        xc = min(max(xc, 0.0), 1.0)
        yc = min(max(yc, 0.0), 1.0)
        bw = min(max(bw, 0.0), 1.0)
        bh = min(max(bh, 0.0), 1.0)

        width = bw * image_width
        height = bh * image_height
        if width <= 0 or height <= 0:
            logging.warning("Zero-area box in %s: %s", label_file, line)
            continue

        x_min = max((xc - bw / 2) * image_width, 0.0)
        y_min = max((yc - bh / 2) * image_height, 0.0)

        annotation = {
            "id": next_annotation_id,
            "image_id": image_id,
            "category_id": class_id + 1,
            "bbox": [x_min, y_min, width, height],
            "area": width * height,
            "iscrowd": 0,
        }

        annotations.append(annotation)
        class_ids.add(class_id)
        next_annotation_id += 1

    return annotations, next_annotation_id


def convert_split(
    split_name: str,
    split_root: Path,
    image_folder: str,
    label_folder: str,
    allowed_exts: Sequence[str],
    skip_missing_labels: bool,
) -> Dict[str, object]:
    image_dir = split_root / image_folder
    label_dir = split_root / label_folder

    images: List[Dict] = []
    annotations: List[Dict] = []
    class_ids: Set[int] = set()

    if not image_dir.exists():
        raise FileNotFoundError(f"No images found for split '{split_name}' at {image_dir}")

    label_dir_exists = label_dir.exists()
    if not label_dir_exists:
        logging.warning("Label directory for split '%s' not found at %s", split_name, label_dir)

    files = _image_files(image_dir, allowed_exts)
    if not files:
        logging.warning("No images with extensions %s found under %s", allowed_exts, image_dir)

    annotation_id = 1
    for image_id, image_path in enumerate(files, start=1):
        try:
            with Image.open(image_path) as img:
                width, height = img.size
        except (OSError, FileNotFoundError):
            logging.warning("Unable to open image %s, skipping.", image_path)
            continue

        images.append(
            {
                "id": image_id,
                "file_name": str(image_path.relative_to(split_root.parent)),
                "width": width,
                "height": height,
            }
        )

        if not label_dir_exists:
            continue

        label_file = label_dir / f"{image_path.stem}.txt"
        if not label_file.exists():
            if not skip_missing_labels:
                logging.warning("Label file missing for image %s", image_path.name)
            continue

        new_annotations, annotation_id = _parse_label_file(
            label_file,
            width,
            height,
            image_id,
            annotation_id,
            class_ids,
        )
        annotations.extend(new_annotations)

    return {
        "images": images,
        "annotations": annotations,
        "class_ids": class_ids,
    }


def build_categories(class_ids: Iterable[int], class_names: Optional[List[str]]) -> List[Dict]:
    if class_names:
        max_id = len(class_names) - 1
        missing = [cid for cid in class_ids if cid > max_id]
        if missing:
            raise ValueError(
                f"Found class ids {missing} greater than available names (0-{max_id}). "
                "Please update your names file."
            )
        return [{"id": idx + 1, "name": name} for idx, name in enumerate(class_names)]

    return [{"id": cid + 1, "name": f"class_{cid}"} for cid in sorted(class_ids)]


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    dataset_root = args.dataset_root.expanduser().resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    output_dir = (args.output_dir or (dataset_root / "annotations")).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    class_names = load_class_names(args.names_file)

    split_results: Dict[str, Dict[str, object]] = {}
    all_class_ids: Set[int] = set()
    for split in args.splits:
        split_root = dataset_root / split
        if not split_root.exists():
            if args.allow_missing_splits:
                logging.warning("Split '%s' not found under %s, skipping.", split, dataset_root)
                continue
            raise FileNotFoundError(f"Split '{split}' not found under {dataset_root}")

        logging.info("Processing split '%s'...", split)
        result = convert_split(
            split,
            split_root,
            args.image_folder_name,
            args.label_folder_name,
            args.image_exts,
            args.skip_missing_labels,
        )
        split_results[split] = result
        all_class_ids.update(result["class_ids"])

    if not split_results:
        raise RuntimeError("No splits were processed successfully.")

    categories = build_categories(all_class_ids, class_names)
    for split, result in split_results.items():
        coco_dict = {
            "images": result["images"],
            "annotations": result["annotations"],
            "categories": categories,
        }
        output_path = output_dir / f"instances_{split}.json"
        logging.info("Writing %s (%d images, %d annotations)", output_path, len(result["images"]), len(result["annotations"]))
        with output_path.open("w") as f:
            json.dump(coco_dict, f)

    logging.info("Conversion finished. Files saved to %s", output_dir)


if __name__ == "__main__":
    main()

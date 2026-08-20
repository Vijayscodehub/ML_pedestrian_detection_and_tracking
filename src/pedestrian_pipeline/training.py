from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil

import cv2


@dataclass(frozen=True)
class DatasetPreparationSummary:
    training_images: int
    validation_images: int
    pedestrian_labels: int
    config_path: Path


def prepare_kitti_tracking_yolo_dataset(
    kitti_root: str | Path,
    output_root: str | Path,
    validation_sequences: set[str],
    overwrite: bool = False,
) -> DatasetPreparationSummary:
    """Create a one-class YOLO dataset using KITTI Tracking Pedestrian annotations."""
    root = Path(kitti_root)
    destination = Path(output_root)
    image_root = _resolve_tracking_directory(root, "image_02", "data_tracking_image_2")
    label_root = _resolve_tracking_directory(root, "label_02", "data_tracking_label_2")
    sequences = sorted(path.name for path in image_root.iterdir() if path.is_dir())
    if not sequences:
        raise ValueError(f"No KITTI Tracking image sequences found in {image_root}")
    unknown_sequences = validation_sequences - set(sequences)
    if unknown_sequences:
        raise ValueError(f"Validation sequences are missing from the dataset: {sorted(unknown_sequences)}")
    if destination.exists() and any(destination.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory is not empty: {destination}. Use --overwrite to replace it.")
    if destination.exists() and overwrite:
        shutil.rmtree(destination)

    annotations = _read_pedestrian_annotations(label_root)
    counts = {"train": 0, "val": 0}
    pedestrian_labels = 0
    for sequence in sequences:
        split = "val" if sequence in validation_sequences else "train"
        for image_path in sorted((image_root / sequence).glob("*.png")):
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not read KITTI image: {image_path}")
            height, width = image.shape[:2]
            frame_id = image_path.stem
            target_stem = f"{sequence}_{frame_id}"
            target_image = destination / "images" / split / f"{target_stem}.png"
            target_label = destination / "labels" / split / f"{target_stem}.txt"
            target_image.parent.mkdir(parents=True, exist_ok=True)
            target_label.parent.mkdir(parents=True, exist_ok=True)
            _link_image(image_path, target_image)
            labels = _yolo_labels(annotations.get((sequence, int(frame_id)), []), width, height)
            target_label.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
            counts[split] += 1
            pedestrian_labels += len(labels)

    config_path = destination / "dataset.yaml"
    config_path.write_text(
        f"path: {destination.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: pedestrian\n",
        encoding="utf-8",
    )
    return DatasetPreparationSummary(counts["train"], counts["val"], pedestrian_labels, config_path)


def _resolve_tracking_directory(root: Path, directory: str, archive_directory: str) -> Path:
    unified_directory = root / "training" / directory
    if unified_directory.is_dir():
        return unified_directory
    archive_directory_path = root / archive_directory / "training" / directory
    if archive_directory_path.is_dir():
        return archive_directory_path
    raise FileNotFoundError(f"Missing KITTI Tracking directory: {unified_directory}")


def _read_pedestrian_annotations(label_root: Path) -> dict[tuple[str, int], list[tuple[float, float, float, float]]]:
    annotations: dict[tuple[str, int], list[tuple[float, float, float, float]]] = {}
    for labels_path in label_root.glob("*.txt"):
        sequence = labels_path.stem
        for line in labels_path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) < 10 or fields[2] != "Pedestrian":
                continue
            annotations.setdefault((sequence, int(fields[0])), []).append(tuple(map(float, fields[6:10])))
    return annotations


def _yolo_labels(boxes: list[tuple[float, float, float, float]], image_width: int, image_height: int) -> list[str]:
    labels: list[str] = []
    for left, top, right, bottom in boxes:
        left, right = sorted((max(0.0, left), min(float(image_width), right)))
        top, bottom = sorted((max(0.0, top), min(float(image_height), bottom)))
        if right <= left or bottom <= top:
            continue
        center_x = (left + right) / (2 * image_width)
        center_y = (top + bottom) / (2 * image_height)
        width = (right - left) / image_width
        height = (bottom - top) / image_height
        labels.append(f"0 {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")
    return labels


def _link_image(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        destination.symlink_to(source.resolve())
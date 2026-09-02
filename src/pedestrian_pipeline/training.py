from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil

import cv2

from .depth import colorize_depth, rasterize_camera_depth
from .kitti import KittiTrackingSequence


@dataclass(frozen=True)
class DatasetPreparationSummary:
    training_images: int
    validation_images: int
    test_images: int
    skipped_missing_lidar: int
    pedestrian_labels: int
    config_path: Path


def prepare_kitti_tracking_yolo_dataset(
    kitti_root: str | Path,
    output_root: str | Path,
    validation_sequences: set[str],
    overwrite: bool = False,
    test_sequences: set[str] | None = None,
    image_kind: str = "rgb",
    require_lidar: bool = False,
) -> DatasetPreparationSummary:
    """Create an RGB or camera-aligned depth YOLO dataset from KITTI Tracking."""
    root = Path(kitti_root)
    destination = Path(output_root)
    image_root = _resolve_tracking_directory(root, "image_02", "data_tracking_image_2")
    label_root = _resolve_tracking_directory(root, "label_02", "data_tracking_label_2")
    paired_dataset = require_lidar or image_kind == "depth"
    lidar_root = (
        _resolve_tracking_directory(root, "velodyne", "data_tracking_velodyne") if paired_dataset else None
    )
    sequences = sorted(path.name for path in image_root.iterdir() if path.is_dir())
    if not sequences:
        raise ValueError(f"No KITTI Tracking image sequences found in {image_root}")
    if image_kind not in {"rgb", "depth"}:
        raise ValueError("image_kind must be 'rgb' or 'depth'")
    test_sequences = test_sequences or set()
    if validation_sequences & test_sequences:
        raise ValueError("Validation and test sequences must not overlap")
    unknown_sequences = (validation_sequences | test_sequences) - set(sequences)
    if unknown_sequences:
        raise ValueError(f"Split sequences are missing from the dataset: {sorted(unknown_sequences)}")
    if destination.exists() and any(destination.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory is not empty: {destination}. Use --overwrite to replace it.")
    if destination.exists() and overwrite:
        shutil.rmtree(destination)

    annotations = _read_pedestrian_annotations(label_root)
    counts = {"train": 0, "val": 0, "test": 0}
    skipped_missing_lidar = 0
    pedestrian_labels = 0
    for sequence in sequences:
        split = _split_for_sequence(sequence, validation_sequences, test_sequences)
        tracking_sequence = KittiTrackingSequence(root, sequence) if image_kind == "depth" else None
        for index, image_path in enumerate(sorted((image_root / sequence).glob("*.png"))):
            frame_id = image_path.stem
            lidar_path = lidar_root / sequence / f"{frame_id}.bin" if lidar_root is not None else None
            if paired_dataset and (lidar_path is None or not lidar_path.is_file()):
                skipped_missing_lidar += 1
                continue
            frame = tracking_sequence[index] if tracking_sequence is not None else None
            image = frame.image if frame is not None else cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not read KITTI image: {image_path}")
            height, width = image.shape[:2]
            target_stem = f"{sequence}_{frame_id}"
            target_image = destination / "images" / split / f"{target_stem}.png"
            target_label = destination / "labels" / split / f"{target_stem}.txt"
            target_image.parent.mkdir(parents=True, exist_ok=True)
            target_label.parent.mkdir(parents=True, exist_ok=True)
            if image_kind == "rgb":
                _link_image(image_path, target_image)
            else:
                pixels, camera_points = frame.calibration.project_velodyne(frame.lidar, (height, width))
                depth_map = rasterize_camera_depth(pixels, camera_points, (height, width))
                if not cv2.imwrite(str(target_image), colorize_depth(depth_map)):
                    raise ValueError(f"Could not write depth image: {target_image}")
            labels = _yolo_labels(annotations.get((sequence, int(frame_id)), []), width, height)
            target_label.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
            counts[split] += 1
            pedestrian_labels += len(labels)

    config_path = destination / "dataset.yaml"
    config_lines = [
        f"path: {destination.resolve()}",
        "train: images/train",
        "val: images/val",
    ]
    if test_sequences:
        config_lines.append("test: images/test")
    config_lines.extend(("names:", "  0: pedestrian"))
    config_path.write_text("\n".join(config_lines) + "\n", encoding="utf-8")
    return DatasetPreparationSummary(
        counts["train"], counts["val"], counts["test"], skipped_missing_lidar, pedestrian_labels, config_path
    )


def _split_for_sequence(sequence: str, validation_sequences: set[str], test_sequences: set[str]) -> str:
    if sequence in test_sequences:
        return "test"
    if sequence in validation_sequences:
        return "val"
    return "train"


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
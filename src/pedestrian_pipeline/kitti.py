from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .calibration import KittiCalibration


@dataclass(frozen=True)
class KittiFrame:
    frame_id: str
    image: np.ndarray
    lidar: np.ndarray
    calibration: KittiCalibration
    labels: list[str]


class KittiObjectDataset:
    def __init__(self, root: str | Path, split: str = "training") -> None:
        self.root = Path(root) / split
        self.image_dir = self.root / "image_2"
        self.lidar_dir = self.root / "velodyne"
        self.calib_dir = self.root / "calib"
        self.label_dir = self.root / "label_2"
        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Missing KITTI image directory: {self.image_dir}")
        self.frame_ids = sorted(path.stem for path in self.image_dir.glob("*.png"))

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, index: int) -> KittiFrame:
        frame_id = self.frame_ids[index]
        image = cv2.imread(str(self.image_dir / f"{frame_id}.png"))
        if image is None:
            raise ValueError(f"Could not read image for frame {frame_id}")
        lidar = np.fromfile(self.lidar_dir / f"{frame_id}.bin", dtype=np.float32).reshape(-1, 4)
        labels_path = self.label_dir / f"{frame_id}.txt"
        labels = labels_path.read_text(encoding="utf-8").splitlines() if labels_path.exists() else []
        return KittiFrame(
            frame_id=frame_id,
            image=image,
            lidar=lidar,
            calibration=KittiCalibration.from_file(self.calib_dir / f"{frame_id}.txt"),
            labels=labels,
        )


class KittiTrackingSequence:
    """One temporally ordered KITTI Tracking training sequence."""

    def __init__(self, root: str | Path, sequence: str) -> None:
        self.root = Path(root)
        self.sequence = f"{int(sequence):04d}"
        self.image_dir = self._resolve_directory("image_02", "data_tracking_image_2") / self.sequence
        self.lidar_dir = self._resolve_directory("velodyne", "data_tracking_velodyne") / self.sequence
        self.calib_dir = self._resolve_directory("calib", "data_tracking_calib")
        self.label_dir = self._resolve_directory("label_02", "data_tracking_label_2")

        for directory in (self.image_dir, self.lidar_dir):
            if not directory.is_dir():
                raise FileNotFoundError(f"Missing KITTI Tracking sequence directory: {directory}")

        calibration_path = self.calib_dir / f"{self.sequence}.txt"
        if not calibration_path.is_file():
            raise FileNotFoundError(f"Missing KITTI Tracking calibration file: {calibration_path}")
        self.calibration = KittiCalibration.from_file(calibration_path)
        self.frame_ids = sorted(path.stem for path in self.image_dir.glob("*.png"))
        if not self.frame_ids:
            raise ValueError(f"No PNG frames found in {self.image_dir}")
        self.labels_by_frame = self._load_labels()

    def _resolve_directory(self, name: str, archive_directory: str) -> Path:
        unified_directory = self.root / "training" / name
        if unified_directory.is_dir():
            return unified_directory
        return self.root / archive_directory / "training" / name

    def _load_labels(self) -> dict[str, list[str]]:
        labels_path = self.label_dir / f"{self.sequence}.txt"
        if not labels_path.is_file():
            return {}
        labels_by_frame: dict[str, list[str]] = {}
        for label in labels_path.read_text(encoding="utf-8").splitlines():
            fields = label.split(maxsplit=1)
            if not fields:
                continue
            frame_id = f"{int(fields[0]):06d}"
            labels_by_frame.setdefault(frame_id, []).append(label)
        return labels_by_frame

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, index: int) -> KittiFrame:
        frame_id = self.frame_ids[index]
        image = cv2.imread(str(self.image_dir / f"{frame_id}.png"))
        if image is None:
            raise ValueError(f"Could not read image for tracking frame {frame_id}")
        lidar_path = self.lidar_dir / f"{frame_id}.bin"
        if not lidar_path.is_file():
            raise FileNotFoundError(f"Missing LiDAR point cloud for tracking frame {frame_id}: {lidar_path}")
        lidar = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 4)
        return KittiFrame(
            frame_id=frame_id,
            image=image,
            lidar=lidar,
            calibration=self.calibration,
            labels=self.labels_by_frame.get(frame_id, []),
        )

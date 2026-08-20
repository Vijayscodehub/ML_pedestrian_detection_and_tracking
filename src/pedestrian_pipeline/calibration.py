from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _read_calibration(path: Path) -> dict[str, np.ndarray]:
    values: dict[str, np.ndarray] = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            if ":" in line:
                key, raw_values = line.split(":", 1)
            else:
                fields = line.split(maxsplit=1)
                if len(fields) != 2:
                    continue
                key, raw_values = fields
            numbers = np.fromstring(raw_values, sep=" ")
            if not numbers.size:
                continue
            values[key.strip()] = numbers
    return values


@dataclass(frozen=True)
class KittiCalibration:
    """Projection matrices used by the KITTI object dataset."""

    p2: np.ndarray
    r0_rect: np.ndarray
    tr_velo_to_cam: np.ndarray

    @classmethod
    def from_file(cls, path: str | Path) -> "KittiCalibration":
        values = _read_calibration(Path(path))
        try:
            p2 = values["P2"].reshape(3, 4)
            rect_values = next(
                (values[key] for key in ("R0_rect", "R_rect_00", "R_rect") if key in values),
                None,
            )
            velo_to_cam_values = next(
                (values[key] for key in ("Tr_velo_to_cam", "Tr_velo_cam") if key in values),
                None,
            )
            if rect_values is None:
                raise KeyError("R0_rect, R_rect_00, or R_rect")
            if velo_to_cam_values is None:
                raise KeyError("Tr_velo_to_cam or Tr_velo_cam")
            r0_rect = rect_values.reshape(3, 3)
            velo_to_cam = velo_to_cam_values.reshape(3, 4)
        except KeyError as error:
            raise ValueError(f"Missing KITTI calibration field: {error.args[0]}") from error
        return cls(p2=p2, r0_rect=r0_rect, tr_velo_to_cam=velo_to_cam)

    def project_velodyne(self, points: np.ndarray, image_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Return image pixels and camera-frame points visible in the image."""
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError("points must have shape (N, 3) or (N, 4)")
        xyz = points[:, :3]
        camera = (self.r0_rect @ self.tr_velo_to_cam[:, :3]) @ xyz.T
        camera += (self.r0_rect @ self.tr_velo_to_cam[:, 3:4])
        projected = self.p2[:, :3] @ camera + self.p2[:, 3:4]
        depth = projected[2]
        pixels = (projected[:2] / np.maximum(depth, 1e-8)).T
        height, width = image_shape
        valid = (depth > 0) & (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
        valid &= (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
        return pixels[valid], camera.T[valid]

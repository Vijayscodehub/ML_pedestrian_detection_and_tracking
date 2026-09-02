from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    box: np.ndarray
    confidence: float
    class_id: int
    track_id: int | None = None
    depth: float | None = None
    position: np.ndarray | None = None
    range_m: float | None = None
    lidar_point_count: int = 0


class YoloByteTrack:
    """YOLO person detection with Ultralytics' built-in ByteTrack tracker."""

    def __init__(self, weights: str = "yolo11n.pt", confidence: float = 0.10, tracker: str = "bytetrack.yaml") -> None:
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError("Install requirements.txt before using YOLO detection") from error
        self.model = YOLO(weights)
        self.confidence = confidence
        self.tracker = tracker

    def track(self, image: np.ndarray) -> list[Detection]:
        results = self.model.track(
            image,
            persist=True,
            tracker=self.tracker,
            classes=[0],
            conf=self.confidence,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        ids = boxes.id.int().cpu().numpy() if boxes.id is not None else [None] * len(boxes)
        return [
            Detection(
                box=box.cpu().numpy(),
                confidence=float(score),
                class_id=int(class_id),
                track_id=None if track_id is None else int(track_id),
            )
            for box, score, class_id, track_id in zip(
                boxes.xyxy, boxes.conf, boxes.cls, ids
            )
        ]

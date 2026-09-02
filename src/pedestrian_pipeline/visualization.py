from __future__ import annotations

import cv2
import numpy as np

from .detector import Detection


def draw_detections(image: np.ndarray, detections: list[Detection], pixels: np.ndarray) -> np.ndarray:
    output = image.copy()
    for pixel in pixels[:: max(1, len(pixels) // 500)]:
        cv2.circle(output, tuple(np.round(pixel).astype(int)), 1, (255, 180, 0), -1)
    for detection in detections:
        left, top, right, bottom = np.round(detection.box).astype(int)
        cv2.rectangle(output, (left, top), (right, bottom), (0, 220, 0), 2)
        label = f"person {detection.confidence:.2f}"
        if detection.track_id is not None:
            label = f"ID {detection.track_id} | {label}"
        if detection.range_m is not None:
            label += f" | {detection.range_m:.1f}m ({detection.lidar_point_count} pts)"
        elif detection.depth is not None:
            label += f" | z={detection.depth:.1f}m"
        cv2.putText(output, label, (left, max(20, top - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 2)
    return output

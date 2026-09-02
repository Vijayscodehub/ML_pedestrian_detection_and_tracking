from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pedestrian_pipeline.detector import Detection, YoloByteTrack
from pedestrian_pipeline.evaluation import TrackObservation, write_tracking_predictions
from pedestrian_pipeline.fusion import associate_lidar_points
from pedestrian_pipeline.kitti import KittiTrackingSequence
from pedestrian_pipeline.visualization import draw_detections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO, LiDAR fusion, and ByteTrack on a KITTI Tracking sequence")
    parser.add_argument("--kitti-root", required=True, help="KITTI Tracking root or directory containing extracted archives")
    parser.add_argument("--sequence", required=True, help="Four-digit KITTI Tracking sequence, for example 0000")
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--output", default="outputs/tracking")
    parser.add_argument("--confidence", type=float, default=0.10)
    parser.add_argument("--tracker", default="bytetrack.yaml", help="Ultralytics tracker YAML configuration")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = KittiTrackingSequence(args.kitti_root, args.sequence)
    detector = YoloByteTrack(args.weights, args.confidence, args.tracker)
    output_dir = Path(args.output) / dataset.sequence
    output_dir.mkdir(parents=True, exist_ok=True)
    end = min(len(dataset), args.start + args.limit)
    if args.start >= end:
        raise ValueError(f"No frames selected; sequence {dataset.sequence} contains {len(dataset)} frames")

    predictions: list[TrackObservation] = []
    fused_detections: list[dict[str, object]] = []
    for index in range(args.start, end):
        frame = dataset[index]
        pixels, camera_points = frame.calibration.project_velodyne(frame.lidar, frame.image.shape[:2])
        detections: list[Detection] = []
        for detection in detector.track(frame.image):
            association = associate_lidar_points(detection.box, pixels, camera_points)
            fused_detection = Detection(
                box=detection.box,
                confidence=detection.confidence,
                class_id=detection.class_id,
                track_id=detection.track_id,
                depth=None if association is None else association.depth,
                position=None if association is None else association.position,
                range_m=None if association is None else association.range_m,
                lidar_point_count=0 if association is None else association.point_count,
            )
            detections.append(fused_detection)
            fused_detections.append(
                {
                    "frame_id": frame.frame_id,
                    "track_id": fused_detection.track_id,
                    "box_xyxy": fused_detection.box.tolist(),
                    "confidence": fused_detection.confidence,
                    "camera_position_m": None if fused_detection.position is None else fused_detection.position.tolist(),
                    "depth_m": fused_detection.depth,
                    "range_m": fused_detection.range_m,
                    "lidar_point_count": fused_detection.lidar_point_count,
                }
            )
            if detection.track_id is not None:
                predictions.append(
                    TrackObservation(int(frame.frame_id), detection.track_id, detection.box, detection.confidence)
                )
        destination = output_dir / f"{frame.frame_id}.jpg"
        cv2.imwrite(str(destination), draw_detections(frame.image, detections, pixels))
        track_ids = sorted(detection.track_id for detection in detections if detection.track_id is not None)
        print(f"{dataset.sequence}/{frame.frame_id}: {len(detections)} pedestrians, track IDs {track_ids} -> {destination}")
    predictions_path = output_dir / "predictions.txt"
    write_tracking_predictions(predictions_path, predictions)
    print(f"Tracking predictions -> {predictions_path}")
    fusion_path = output_dir / "fused_detections.json"
    fusion_path.write_text(json.dumps(fused_detections, indent=2) + "\n", encoding="utf-8")
    print(f"Metric LiDAR associations -> {fusion_path}")


if __name__ == "__main__":
    main()
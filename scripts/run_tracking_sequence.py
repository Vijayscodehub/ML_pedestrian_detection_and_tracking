from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pedestrian_pipeline.detector import Detection, YoloByteTrack
from pedestrian_pipeline.evaluation import TrackObservation, write_tracking_predictions
from pedestrian_pipeline.fusion import estimate_depth_and_position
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
    parser.add_argument("--confidence", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = KittiTrackingSequence(args.kitti_root, args.sequence)
    detector = YoloByteTrack(args.weights, args.confidence)
    output_dir = Path(args.output) / dataset.sequence
    output_dir.mkdir(parents=True, exist_ok=True)
    end = min(len(dataset), args.start + args.limit)
    if args.start >= end:
        raise ValueError(f"No frames selected; sequence {dataset.sequence} contains {len(dataset)} frames")

    predictions: list[TrackObservation] = []
    for index in range(args.start, end):
        frame = dataset[index]
        pixels, camera_points = frame.calibration.project_velodyne(frame.lidar, frame.image.shape[:2])
        detections: list[Detection] = []
        for detection in detector.track(frame.image):
            depth, position = estimate_depth_and_position(detection.box, pixels, camera_points)
            detections.append(
                Detection(detection.box, detection.confidence, detection.class_id, detection.track_id, depth, position)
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


if __name__ == "__main__":
    main()
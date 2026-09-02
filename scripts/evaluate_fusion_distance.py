from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pedestrian_pipeline.evaluation import evaluate_lidar_distance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate calibrated LiDAR pedestrian-distance estimates against KITTI labels")
    parser.add_argument("--kitti-root", required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--fused-detections", required=True)
    parser.add_argument("--output", required=True, help="JSON report destination")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sequence = f"{int(args.sequence):04d}"
    root = Path(args.kitti_root)
    labels_path = root / "training" / "label_02" / f"{sequence}.txt"
    if not labels_path.is_file():
        labels_path = root / "data_tracking_label_2" / "training" / "label_02" / f"{sequence}.txt"
    if not labels_path.is_file():
        raise FileNotFoundError(f"Missing KITTI Tracking labels: {labels_path}")

    end_frame = None if args.limit is None else args.start + args.limit
    metrics = evaluate_lidar_distance(
        labels_path, args.fused_detections, args.iou_threshold, start_frame=args.start, end_frame=end_frame
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(asdict(metrics), indent=2) + "\n", encoding="utf-8")
    print(f"Matched pedestrian detections: {metrics.matched_detections}")
    print(f"Matched detections with LiDAR: {metrics.matched_with_lidar} ({metrics.lidar_coverage:.1%})")
    print(f"Median absolute range error: {metrics.overall.median_absolute_range_error_m} m")
    print(f"90th percentile range error: {metrics.overall.p90_absolute_range_error_m} m")
    print(f"Distance evaluation report -> {destination}")


if __name__ == "__main__":
    main()
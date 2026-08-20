from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pedestrian_pipeline.evaluation import evaluate_pedestrian_tracking


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate pedestrian tracking predictions against KITTI labels")
    parser.add_argument("--kitti-root", required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--predictions", required=True)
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
    metrics = evaluate_pedestrian_tracking(
        labels_path,
        args.predictions,
        args.iou_threshold,
        start_frame=args.start,
        end_frame=end_frame,
    )
    print(f"Ground-truth pedestrian boxes: {metrics.ground_truth_detections}")
    print(f"Predicted pedestrian boxes: {metrics.predicted_detections}")
    print(f"False negatives: {metrics.false_negatives}")
    print(f"False positives: {metrics.false_positives}")
    print(f"ID switches: {metrics.id_switches}")
    print(f"MOTA: {metrics.mota:.4f}")
    print(f"IDF1: {metrics.idf1:.4f}")


if __name__ == "__main__":
    main()
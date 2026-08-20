from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pedestrian_pipeline.training import prepare_kitti_tracking_yolo_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert KITTI Tracking Pedestrian labels to a one-class YOLO dataset")
    parser.add_argument("--kitti-root", required=True, help="KITTI Tracking root or directory containing extracted archives")
    parser.add_argument("--output", default="datasets/kitti_tracking_pedestrian")
    parser.add_argument("--validation-sequences", default="0017,0018,0019,0020")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validation_sequences = {sequence.strip() for sequence in args.validation_sequences.split(",") if sequence.strip()}
    summary = prepare_kitti_tracking_yolo_dataset(
        args.kitti_root,
        args.output,
        validation_sequences,
        overwrite=args.overwrite,
    )
    print(f"Training images: {summary.training_images}")
    print(f"Validation images: {summary.validation_images}")
    print(f"Pedestrian labels: {summary.pedestrian_labels}")
    print(f"YOLO configuration: {summary.config_path}")


if __name__ == "__main__":
    main()
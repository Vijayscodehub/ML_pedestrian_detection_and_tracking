from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pedestrian_pipeline.depth import colorize_depth, rasterize_camera_depth
from pedestrian_pipeline.kitti import KittiTrackingSequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate calibrated camera-view LiDAR depth images from KITTI Tracking")
    parser.add_argument("--kitti-root", required=True, help="KITTI Tracking root or directory containing extracted archives")
    parser.add_argument("--sequence", required=True, help="Four-digit KITTI Tracking sequence, for example 0000")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--output", default="outputs/depth-images")
    parser.add_argument("--max-depth", type=float, default=80.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = KittiTrackingSequence(args.kitti_root, args.sequence)
    output_dir = Path(args.output) / dataset.sequence
    output_dir.mkdir(parents=True, exist_ok=True)
    end = min(len(dataset), args.start + args.limit)
    if args.start >= end:
        raise ValueError(f"No frames selected; sequence {dataset.sequence} contains {len(dataset)} frames")

    for index in range(args.start, end):
        frame = dataset[index]
        pixels, camera_points = frame.calibration.project_velodyne(frame.lidar, frame.image.shape[:2])
        depth_map = rasterize_camera_depth(pixels, camera_points, frame.image.shape)
        destination = output_dir / f"{frame.frame_id}.png"
        if not cv2.imwrite(str(destination), colorize_depth(depth_map, args.max_depth)):
            raise ValueError(f"Could not write depth image: {destination}")
        print(f"{dataset.sequence}/{frame.frame_id}: {int(np.count_nonzero(depth_map))} depth pixels -> {destination}")


if __name__ == "__main__":
    main()
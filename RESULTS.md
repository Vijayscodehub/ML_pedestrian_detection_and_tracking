# Experiment Results

## Setup

- Detector: YOLO11n, one `pedestrian` class
- Training: 20 epochs, image size 640, batch size 4, CPU
- Dataset split: KITTI Tracking sequences 0015-0017 validation; 0018-0020 test

## Detector Validation

| Input | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 | Inference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB | 730 | 3,561 | 0.581 | 0.487 | 0.509 | 0.202 | 15.1 ms/image |
| Camera-aligned LiDAR depth | 730 | 3,561 | 0.586 | 0.351 | 0.424 | 0.172 | 14.3 ms/image |

RGB has substantially higher recall and mAP than the depth-only baseline. The depth-rendered images are useful as a detector baseline but are not metric distance ground truth.

Local validation reports (generated and intentionally ignored by Git):

- `outputs/validation/kitti_pedestrian_rgb_best/results.txt`
- `outputs/validation/kitti_pedestrian_depth_best/results.txt`

## RGB-LiDAR Fusion Run

The trained RGB detector was run with synchronized raw Velodyne point clouds and sequence calibration on KITTI Tracking sequence 0015, frames 000000 through 000099.

| Metric | Result |
| --- | ---: |
| Frames processed | 100 |
| RGB pedestrian detections | 63 across 36 frames |
| Detections with LiDAR range | 63 of 63 |
| Estimated range, minimum / median / maximum | 8.42 m / 14.55 m / 30.31 m |

For each RGB detection, the pipeline projects raw LiDAR into the camera, selects points in the 2D box, rejects depth outliers, and records a robust camera-frame position, forward depth, straight-line range, and retained point count.

Local generated fusion outputs:

- `outputs/fused-rgb-lidar/0015/fused_detections.json`
- `outputs/fused-rgb-lidar/0015/predictions.txt`
- `outputs/fused-rgb-lidar/0015/000000.jpg` through `000099.jpg`
- `outputs/fused-rgb-lidar/0015/results.txt`

## Tracking Evaluation

The current tracker is ByteTrack using RGB detections; LiDAR records distance but does not yet influence track matching.

| Metric | Result |
| --- | ---: |
| Ground-truth pedestrian boxes | 382 |
| Confirmed tracked boxes | 29 |
| False negatives | 357 |
| False positives | 4 |
| ID switches | 0 |
| MOTA | 0.0550 |
| IDF1 | 0.1168 |

The metric-range portion works for all detections in this run. Tracking performance is not yet strong because many pedestrians are missed by the detector and the evaluator receives only ByteTrack-confirmed tracks.

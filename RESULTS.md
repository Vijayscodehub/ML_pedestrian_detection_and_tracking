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

## LiDAR Distance Accuracy on Validation Data

The distance evaluator compared predicted positions from calibrated raw LiDAR
with KITTI's camera-frame pedestrian positions. It uses frame-level IoU 0.5
matching and evaluates only detections that match a labelled pedestrian.

| Metric | Result |
| --- | ---: |
| Validation sequences | 0015, 0016, 0017 |
| Matched pedestrian detections | 1,412 |
| Matched detections with LiDAR | 1,412 (100.0%) |
| Median absolute range error | 0.125 m |
| Mean absolute range error | 0.328 m |
| 90th percentile range error | 0.674 m |
| Range bias | -0.152 m |
| Median 3D position error | 0.842 m |

The range estimate is slightly biased toward underestimation. Accuracy is
best at 20-30 m (median absolute range error 0.059 m) and weakest below 10 m
(0.196 m); the latter also has the largest 90th-percentile error (0.830 m).
The perfect LiDAR coverage applies only after successful 2D detection and IoU
matching; it does not measure missed pedestrians.

Local generated report:

- `outputs/fused-rgb-lidar-validation/distance_evaluation.json`

## Development Experiments

Two candidate LiDAR depth-cluster methods were compared with the production
robust-median association on the same 1,412 matched validation detections.
Neither improved the current method, so the robust median remains selected.

| Association method | Median absolute range error | 90th percentile range error |
| --- | ---: | ---: |
| Production robust median | 0.125 m | 0.674 m |
| 10th-percentile depth cluster | 0.169 m | 0.970 m |
| 25th-percentile depth cluster | 0.161 m | 0.793 m |

On the fixed 100-frame development interval from sequence 0015, reducing the
detector threshold from 0.25 to 0.10 increased raw 2D detections from 63 to 99.
Across all validation sequences with default ByteTrack thresholds, the lower
threshold improved aggregate MOTA from 0.2486 to 0.2539. It is therefore the
selected tracking detector threshold. The sequence-level results are below.

| Sequence | MOTA at 0.25 | MOTA at 0.10 | IDF1 at 0.25 | IDF1 at 0.10 |
| --- | ---: | ---: | ---: | ---: |
| 0015 | 0.0771 | 0.0957 | 0.1872 | 0.1937 |
| 0016 | 0.3493 | 0.3439 | 0.3798 | 0.3801 |
| 0017 | 0.1522 | 0.1726 | 0.3662 | 0.3976 |

Lowering ByteTrack's track-initiation threshold as well produced 33 confirmed
tracks but four ID switches on the 100-frame interval, reducing MOTA to 0.0445
and IDF1 to 0.1012. The low-confidence ByteTrack profile is not selected.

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

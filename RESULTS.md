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

## Held-Out RGB Detector Comparison

Both checkpoints were evaluated on the labelled KITTI test split (sequences
0018-0020; 2,235 images and 6,088 pedestrian instances) with image size 640
and batch size 4.

| Model | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | ---: | ---: | ---: | ---: |
| Original RGB baseline | 0.524 | 0.398 | 0.406 | 0.134 |
| Fine-tuned RGB detector | 0.552 | 0.446 | 0.474 | 0.169 |
| Change | +0.028 | +0.048 | +0.069 | +0.035 |

The fine-tuned RGB checkpoint improved recall by 4.8 percentage points while
also increasing precision and both mAP measures. It should replace the
baseline checkpoint for the next fixed-settings fusion and tracking run.

Checkpoints evaluated:

- `outputs/training/kitti_pedestrian_rgb_full/weights/best.pt`
- `runs/detect/outputs/training/kitti_pedestrian_rgb_finetune_lr001/weights/best.pt`

Local generated evaluation reports:

- `runs/detect/runs/detect/outputs/evaluation/rgb_baseline_test/`
- `runs/detect/runs/detect/outputs/evaluation/rgb_finetune_test/`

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

## Fixed-Settings Detector Integration Check

The original and fine-tuned RGB checkpoints were each run through the same
camera-LiDAR-ByteTrack pipeline on sequence 0000, frames 000000-000019. Both
runs used confidence 0.10, default ByteTrack settings, and the production
robust-median LiDAR association.

| Model | Raw detector detections | ByteTrack-confirmed boxes | False negatives | False positives | ID switches | MOTA | IDF1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original RGB baseline | 4 | 4 | 2 | 0 | 0 | 0.6667 | 0.8000 |
| Fine-tuned RGB detector | 11 | 4 | 2 | 0 | 0 | 0.6667 | 0.8000 |

The fine-tuned detector supplied seven additional candidates, but ByteTrack
did not assign them IDs, so the current tracker evaluation was unchanged.
This is a controlled integration check on the historical baseline interval,
not a final held-out tracking result.

Local generated outputs:

- `outputs/tracking-rgb-baseline-fixed-settings/0000/`
- `outputs/tracking-rgb-finetune-fixed-settings/0000/`

## Fine-Tuned Detector Tracking Validation

The fine-tuned RGB checkpoint was evaluated across the validation sequences
0015-0017 with confidence 0.10, default ByteTrack settings, and the production
robust-median LiDAR association. The existing selected baseline predictions
were re-evaluated with the same tracking metric script.

| Sequence | Baseline MOTA | Fine-tuned MOTA | Baseline IDF1 | Fine-tuned IDF1 |
| --- | ---: | ---: | ---: | ---: |
| 0015 | 0.0957 | 0.0319 | 0.1937 | 0.1556 |
| 0016 | 0.3439 | 0.3192 | 0.3801 | 0.2832 |
| 0017 | 0.1726 | 0.3235 | 0.3976 | 0.5019 |
| Aggregate MOTA | 0.2539 | 0.2595 | - | - |

| Sequence | Model | False negatives | False positives | ID switches | MOTA | IDF1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0015 | Baseline | 602 | 48 | 30 | 0.0957 | 0.1937 |
| 0015 | Fine-tuned | 618 | 78 | 32 | 0.0319 | 0.1556 |
| 0016 | Baseline | 928 | 289 | 113 | 0.3439 | 0.3801 |
| 0016 | Fine-tuned | 935 | 292 | 153 | 0.3192 | 0.2832 |
| 0017 | Baseline | 521 | 114 | 12 | 0.1726 | 0.3976 |
| 0017 | Fine-tuned | 384 | 119 | 26 | 0.3235 | 0.5019 |

The fine-tuned detector reduced aggregate false negatives by 114 and produced
152 more ByteTrack-confirmed boxes, but false positives increased by 38 and ID
switches by 56. The small aggregate MOTA gain was not consistent across
sequences, so the next experiment should tune ByteTrack on validation data
before any final held-out end-to-end run.

### Focused ByteTrack Tuning Sweep

Five conservative adjustments were tested only on sequence 0015 with the
fine-tuned detector. The detection confidence remained 0.10, and LiDAR
association remained the production robust-median method.

| Tracker profile | False negatives | False positives | ID switches | MOTA | IDF1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default ByteTrack | 618 | 78 | 32 | 0.0319 | 0.1556 |
| `match_thresh=0.70` | 627 | 55 | 39 | 0.0412 | 0.1674 |
| `new_track_thresh=0.35` | 620 | 73 | 29 | 0.0399 | 0.1588 |
| Both adjustments | 628 | 55 | 32 | 0.0492 | 0.1719 |
| `track_buffer=60` | 618 | 78 | 32 | 0.0319 | 0.1556 |
| `fuse_score=False` | 575 | 110 | 44 | 0.0306 | 0.1655 |

The combined profile was the best fine-tuned trial, but it remains below the
baseline on this sequence (MOTA 0.0957, IDF1 0.1937). Disabling score fusion
also increased false positives and ID switches. No custom profile is selected;
the project retains default ByteTrack settings with detection confidence 0.10.

Local generated fine-tuned outputs:

- `outputs/tracking-rgb-finetune-full-validation/0015/`
- `outputs/tracking-rgb-finetune-full-validation/0016/`
- `outputs/tracking-rgb-finetune-full-validation/0017/`

## Final Held-Out End-to-End Evaluation

The selected pipeline was run once on every held-out test frame: the
fine-tuned RGB checkpoint, confidence 0.10, default ByteTrack, and the
production robust-median LiDAR association. The test split contains 2,235
frames across sequences 0018-0020. Only sequence 0019 has Pedestrian labels,
so it is the only sequence that supports recall, IDF1, and MOTA measurement.

| Sequence | Frames | Pedestrian labels | Raw detector candidates | ByteTrack-confirmed boxes |
| --- | ---: | ---: | ---: | ---: |
| 0018 | 339 | 0 | 10 | 0 |
| 0019 | 1,059 | 6,088 | 3,779 | 3,471 |
| 0020 | 837 | 0 | 39 | 0 |

On the pedestrian-labelled held-out sequence 0019, the pipeline produced 3,471
confirmed tracked boxes, 3,602 false negatives, 985 false positives, and 242
ID switches. This gives MOTA 0.2068 and IDF1 0.3237. The two sequences without
Pedestrian labels produced no ByteTrack-confirmed pedestrian tracks, despite a
small number of raw detector candidates.

Local generated final outputs:

- `outputs/final-tracking-rgb-finetuned/0018/`
- `outputs/final-tracking-rgb-finetuned/0019/`
- `outputs/final-tracking-rgb-finetuned/0020/`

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

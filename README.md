<div align="center">

# Camera–LiDAR Pedestrian Detection, Depth estimation & Tracking

**Pedestrian detection, LiDAR-based 3D localization and multi-object tracking on KITTI, in plain Python (no ROS)**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11n-111F68)
![Tracker](https://img.shields.io/badge/Tracker-ByteTrack-6A5ACD)
![Dataset](https://img.shields.io/badge/Dataset-KITTI%20Tracking-2E8B57)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

<img src="docs/assets/fusion_0015_000068.jpg" alt="Fused RGB detections with LiDAR range on KITTI sequence 0015" width="100%"/>

<sub>KITTI Tracking seq. 0015, frame 68: fine-tuned YOLO11n detections. Each box shows its LiDAR range and the number of supporting LiDAR points; the projected Velodyne points are drawn in blue.</sub>

</div>

---

## Table of Contents

- [Overview](#overview)
- [Highlights](#highlights)
- [Pipeline](#pipeline)
- [Results](#results)
  - [Detector: RGB vs LiDAR depth](#1-detector-rgb-vs-lidar-depth-input)
  - [RGB–LiDAR fusion](#2-rgblidar-fusion-metric-range-per-detection)
  - [Multi-object tracking](#3-multi-object-tracking)
  - [Qualitative results](#qualitative-results)
- [Dataset](#dataset)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Pretrained Weights](#pretrained-weights)
- [Method Details](#method-details)
- [Project Status](#project-status)
- [Roadmap / Future Work](#roadmap--future-work)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)

---

## Overview

This project builds a camera + LiDAR pedestrian perception pipeline on the
[KITTI](https://www.cvlibs.net/datasets/kitti/) dataset. It does not use ROS.
The pipeline:

1. **detects** pedestrians in camera images with a fine-tuned YOLO11n,
2. **projects** calibrated Velodyne point clouds into the image,
3. **fuses** the two by estimating a robust metric range and 3D position for every 2D box, and
4. **tracks** pedestrians across frames with ByteTrack, then evaluates the tracks with MOTA and IDF1.

### Research question

> *Does adding LiDAR depth information to camera-based pedestrian detection
> improve pedestrian localization and multi-object tracking on KITTI?*

The project compares two ways of using LiDAR:

| Experiment | Detector input | LiDAR use | Tracker |
| --- | --- | --- | --- |
| **A – RGB baseline** | RGB camera image | none | ByteTrack |
| **B – Depth detector** | Camera-aligned, colorized LiDAR depth image | *early*: detector input | – |
| **C – RGB + LiDAR fusion** | RGB camera image | *late*: per-box range & 3D position | ByteTrack |

---

## Highlights

- **Calibrated LiDAR→camera projection** with KITTI `P2`, `R0_rect` and `Tr_velo_to_cam`. It supports both the Object and Tracking calibration key formats.
- **Robust per-box depth**: a median and MAD outlier filter over the in-box LiDAR points. Missing depth is represented as `None`, never as `0`.
- **Fine-tuned single-class YOLO11n** trained on KITTI Tracking, with a strict **sequence-level** train/val/test split to avoid temporal leakage.
- **LiDAR-depth image generator** (nearest point per pixel, turbo colormap) for an early-fusion detector baseline.
- **Accurate LiDAR range:** across 1,412 matched validation pedestrians, the median range error is **0.125 m** (90th percentile 0.67 m), and every matched detection got a LiDAR range.
- **Fine-tuned detector beats the baseline on the held-out test set:** mAP@50 rose from 0.406 to **0.474**, and recall improved by 4.8 points.
- **End-to-end held-out result:** MOTA **0.207**, IDF1 **0.324** on test sequence 0019 (6,088 pedestrian labels).
- **Lightweight MOT and distance evaluators** (IoU matching, MOTA, IDF1, ID switches, range and 3D error) and a unit-tested geometry, dataset and evaluation core.

---

## Pipeline

```text
 KITTI image_02 (RGB) ─────────────► YOLO11n (fine-tuned, 1 class) ──► 2D boxes + confidence
                                                                              │
 KITTI velodyne (.bin) ──► Tr_velo_to_cam ─► R0_rect ─► P2 ──► pixels + camera-frame XYZ
                                                                              │
                                                    points inside each box ◄──┘
                                                              │
                                    median depth ± 3·1.4826·MAD (≥ 0.5 m) outlier rejection
                                                              │
                                       depth_m · range_m · camera_position_m · point_count
                                                              │
                                                     ByteTrack (track IDs)
                                                              │
                     annotated frames · fused_detections.json · predictions.txt · MOTA / IDF1
```

In the early-fusion branch, `generate_depth_images.py` and `prepare_yolo_dataset.py --image-kind depth`
rasterize the projected point cloud into a sparse, camera-aligned depth image. A separate YOLO11n is trained on those images.

<p align="center">
  <img src="docs/assets/rgb_vs_depth_input.jpg" alt="RGB image and camera-aligned LiDAR depth image of the same frame" width="100%"/>
  <br/><sub>The same frame (seq. 0017, frame 0) as the RGB detector sees it (top) and as the depth detector sees it (bottom). In the depth view, the two pedestrians appear as warm silhouettes against the farther, cooler wall. For readability, LiDAR points are enlarged here; the detector's training images are one pixel per point.</sub>
</p>

---

## Results

> All numbers below come from this repository's own runs. The training setup was YOLO11n (COCO-pretrained), **20 epochs, imgsz 640, batch 4, CPU**,
> on a sequence split of **0000–0014 train / 0015–0017 val / 0018–0020 test**. Full write-ups are in [RESULTS.md](RESULTS.md).

### 1. Detector: RGB vs LiDAR depth input

| Input | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 | Inference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RGB** | 730 | 3,561 | 0.581 | **0.487** | **0.509** | **0.202** | 15.1 ms/img |
| Camera-aligned LiDAR depth | 730 | 3,561 | **0.586** | 0.351 | 0.424 | 0.172 | **14.3 ms/img** |

<p align="center">
  <img src="docs/assets/rgb_vs_depth_metrics.svg" alt="Bar chart comparing RGB and depth detector metrics" width="49%"/>
  <img src="docs/assets/map50_per_epoch.svg" alt="Validation mAP@50 per epoch for RGB and depth detectors" width="49%"/>
</p>

#### Held-out test set (sequences 0018–0020, 2,235 images, 6,088 pedestrians)

The RGB detector was fine-tuned further (`kitti_pedestrian_rgb_finetune_lr001`) and compared with the original RGB checkpoint on the untouched test split:

| Model | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | ---: | ---: | ---: | ---: |
| Original RGB baseline | 0.524 | 0.398 | 0.406 | 0.134 |
| **Fine-tuned RGB detector** | **0.552** | **0.446** | **0.474** | **0.169** |
| Change | +0.028 | +0.048 | +0.069 | +0.035 |

**Takeaway:** the RGB and depth detectors reach almost the same precision. The RGB detector finds far more pedestrians: recall is **+13.6 pp** and mAP@50 is **+8.5 pp** higher. Sparse LiDAR depth alone is a weaker detector input. It still works as an independent baseline, and it supports early RGB-D fusion (see [Roadmap](#roadmap--future-work)).

<details>
<summary><b>Precision–recall curves, confusion matrices and training curves</b></summary>

| | RGB | LiDAR depth |
| --- | --- | --- |
| PR curve | <img src="docs/assets/pr_curve_rgb.jpg" width="100%"/> | <img src="docs/assets/pr_curve_depth.jpg" width="100%"/> |
| Confusion matrix (normalized) | <img src="docs/assets/confusion_rgb.jpg" width="100%"/> | <img src="docs/assets/confusion_depth.jpg" width="100%"/> |

<sub>With a single class, the confusion matrix mainly shows the miss rate: the share of ground-truth pedestrians predicted as background.</sub>

**RGB training curves (losses, precision, recall, mAP per epoch)**

<img src="docs/assets/training_curves_rgb.jpg" alt="Ultralytics training curves for the RGB detector" width="100%"/>

| Run | Best epoch | Precision | Recall | mAP@50 | mAP@50-95 | Train time (CPU) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB (`kitti_pedestrian_rgb_full`) | 15 | 0.581 | 0.487 | 0.509 | 0.202 | 3.4 h |
| Depth (`kitti_pedestrian_depth_full`) | 10 | 0.586 | 0.351 | 0.424 | 0.172 | 3.1 h |
| Stage 1 RGB (`kitti_pedestrian`)\* | 19 | 0.708 | 0.487 | 0.564 | 0.235 | 3.8 h |

<sub>\* Stage 1 used an earlier train/val split with no held-out test set (5,628 train / 2,380 val images). Its metrics are not directly comparable to the other two rows. These are the checkpoints committed under `outputs/training/kitti_pedestrian/weights/`.</sub>

</details>

### 2. RGB–LiDAR fusion: metric range per detection

The fine-tuned RGB detector ran on KITTI Tracking **sequence 0015, frames 0–99**, using synchronized raw Velodyne scans and the sequence calibration.

| Metric | Result |
| --- | ---: |
| Frames processed | 100 |
| RGB pedestrian detections | 63 across 36 frames |
| Detections with LiDAR range | **63 / 63 (100 %)** |
| Range: min / median / max | 8.42 m / 14.55 m / 30.31 m |

<p align="center">
  <img src="docs/assets/fusion_range_histogram.svg" alt="Histogram of LiDAR ranges of fused detections" width="70%"/>
</p>

#### LiDAR distance accuracy (validation sequences 0015–0017)

The predicted LiDAR positions were compared with KITTI's labelled camera-frame pedestrian positions, using detections that matched a label at IoU ≥ 0.5:

| Metric | Result |
| --- | ---: |
| Matched pedestrian detections | 1,412 |
| …with a LiDAR estimate | 1,412 (100 %) |
| **Median absolute range error** | **0.125 m** |
| Mean absolute range error | 0.328 m |
| 90th-percentile range error | 0.674 m |
| Range bias | −0.152 m (slight underestimate) |
| Median 3D position error | 0.842 m |

Accuracy is best at 20–30 m (median error 0.059 m) and worst below 10 m (0.196 m), where a box covers more background points.
Two alternative association methods were tested and did not beat the robust median, so it remains the chosen method:

| Association method | Median abs. range error | 90th-pct. range error |
| --- | ---: | ---: |
| **Robust median (selected)** | **0.125 m** | **0.674 m** |
| 10th-percentile depth cluster | 0.169 m | 0.970 m |
| 25th-percentile depth cluster | 0.161 m | 0.793 m |

Each entry in `fused_detections.json` looks like this:

```json
{
  "frame_id": "000059",
  "track_id": null,
  "box_xyxy": [565.71, 157.99, 593.40, 228.79],
  "confidence": 0.398,
  "camera_position_m": [-0.723, 0.407, 19.356],
  "depth_m": 19.356,
  "range_m": 19.374,
  "lidar_point_count": 109
}
```

### 3. Multi-object tracking

The tracker is ByteTrack on RGB detections, scored with IoU ≥ 0.5. *LiDAR is recorded per track but does not yet influence association.*

#### Final held-out result

The final pipeline uses the fine-tuned RGB detector, detection confidence **0.10**, default ByteTrack and robust-median LiDAR association. It was run **once** on all 2,235 test frames. Only sequence 0019 contains pedestrian labels:

| Sequence | Frames | GT pedestrians | Tracked boxes | FN | FP | ID switches | **MOTA** | **IDF1** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0019 | 1,059 | 6,088 | 3,471 | 3,602 | 985 | 242 | **0.207** | **0.324** |

On the two test sequences with no pedestrians (0018, 0020), the pipeline confirmed **no** false pedestrian tracks.

#### Validation (sequences 0015–0017, used for model selection)

| Sequence | Baseline MOTA | Fine-tuned MOTA | Baseline IDF1 | Fine-tuned IDF1 |
| --- | ---: | ---: | ---: | ---: |
| 0015 | 0.096 | 0.032 | 0.194 | 0.156 |
| 0016 | 0.344 | 0.319 | 0.380 | 0.283 |
| 0017 | 0.173 | **0.324** | 0.398 | **0.502** |
| **Aggregate MOTA** | 0.254 | **0.260** | – | – |

How the settings were chosen:

- **Detection threshold:** lowering the confidence from 0.25 to 0.10 raised aggregate validation MOTA from 0.249 to 0.254, so 0.10 was selected.
- **Detector:** the fine-tuned detector reduced misses (114 fewer false negatives), but it added more false positives and ID switches. The net gain was small and varied between sequences.
- **Tracker:** a ByteTrack tuning sweep on sequence 0015 (the [configs/](configs/) profiles: `match_thresh`, `new_track_thresh`, `track_buffer`, `fuse_score`) found no profile that beat the default, so default ByteTrack was kept.

Tracking is **detector-limited**. Most errors are missed pedestrians that are small, distant or occluded. Improving recall, and using LiDAR inside association, are the main next steps (see [Roadmap](#roadmap--future-work)).

### Qualitative results

<p align="center">
  <img src="docs/assets/tracking_0017_sequence.jpg" alt="Tracked pedestrians with persistent IDs over three frames of sequence 0017" width="100%"/>
  <br/><sub><b>Tracking on validation sequence 0017</b> (frames 40, 60, 80): persistent track IDs, confidence and LiDAR range for each pedestrian in a crowded pedestrian zone.</sub>
</p>

<p align="center">
  <img src="docs/assets/fusion_0015_000086.jpg" alt="Fusion output on sequence 0015, frame 86" width="100%"/>
  <br/><sub><b>RGB + LiDAR fusion</b> on seq. 0015, frame 86.</sub>
</p>

<details>
<summary><b>COCO-pretrained vs KITTI fine-tuned detector (same frame)</b></summary>

<img src="docs/assets/pretrained_vs_finetuned_0017_000060.jpg" alt="COCO-pretrained and KITTI fine-tuned YOLO11n tracking output on sequence 0017, frame 60" width="100%"/>

<sub>Seq. 0017, frame 60, tracked with ByteTrack and fused with LiDAR range. The off-the-shelf COCO <code>person</code> model (top) and the one-class model fine-tuned on KITTI (bottom) find a similar set of pedestrians in this frame; each one gets its own track IDs.</sub>

</details>

<details>
<summary><b>Training-label statistics</b></summary>

<img src="docs/assets/label_distribution.jpg" alt="Label statistics of the training set" width="60%"/>

<sub>1,821 training boxes. Most pedestrians are narrower than 5 % of the image width (bottom right). This small-object regime is the main reason for the limited recall.</sub>

</details>

---

## Dataset

The project uses the **KITTI Tracking** benchmark (left color camera `image_02`, `velodyne`, `calib`, `label_02`).
Only the `Pedestrian` class is used. KITTI boxes are converted to one-class YOLO labels by
[scripts/prepare_yolo_dataset.py](scripts/prepare_yolo_dataset.py).

| Split | Sequences | Images | Pedestrian boxes |
| --- | --- | ---: | ---: |
| Train | 0000 – 0014 | 5,039 | 1,821 |
| Val | 0015 – 0017 | 730 | 3,561 |
| Test | 0018 – 0020 | 2,235 | 6,088 |

The split is made **by sequence, not by frame**, so near-duplicate consecutive frames never leak between splits.
The RGB and depth datasets (`kitti_tracking_pedestrian_clean_rgb` / `_clean_depth`) contain **exactly the same frames**: frames without a matching LiDAR scan are dropped from both, so the comparison is fair.

Expected raw layout (either the extracted archive folders or the standard layout works):

```text
Kitti_dataset_tracking/
├── data_tracking_image_2/training/image_02/<seq>/<frame>.png
├── data_tracking_velodyne/training/velodyne/<seq>/<frame>.bin
├── data_tracking_calib/training/calib/<seq>.txt
└── data_tracking_label_2/training/label_02/<seq>.txt
```

The single-frame loader in [run_pipeline.py](scripts/run_pipeline.py) also supports the KITTI **Object** layout (`training/{image_2,velodyne,calib,label_2}`).

> KITTI is licensed under CC BY-NC-SA 3.0, so the data is **not** redistributed here. Download it from the
> [official site](https://www.cvlibs.net/datasets/kitti/eval_tracking.php).

---

## Repository Structure

```text
pedestrian_detection/
├── src/pedestrian_pipeline/
│   ├── kitti.py           # KITTI Object + Tracking loaders (image, LiDAR, calib, labels)
│   ├── calibration.py     # Calibration parsing and Velodyne → camera → image projection
│   ├── depth.py           # Sparse depth rasterization + turbo colorization
│   ├── detector.py        # YOLO + Ultralytics ByteTrack wrapper
│   ├── fusion.py          # In-box LiDAR association, MAD outlier rejection, 3D position
│   ├── training.py        # KITTI Tracking → YOLO dataset conversion (RGB / depth)
│   ├── evaluation.py      # MOTA / IDF1 / IDSW and LiDAR range / 3D-position error
│   └── visualization.py   # Draw boxes, IDs, range and projected points
├── scripts/
│   ├── prepare_yolo_dataset.py         # Build RGB or depth YOLO datasets
│   ├── generate_depth_images.py        # Export camera-aligned LiDAR depth images
│   ├── run_pipeline.py                 # Detection + fusion on KITTI Object frames
│   ├── run_tracking_sequence.py        # Detection + fusion + tracking on a Tracking sequence
│   ├── evaluate_tracking.py            # MOTA / IDF1 against KITTI labels
│   ├── evaluate_fusion_distance.py     # LiDAR range accuracy for one sequence
│   ├── evaluate_fusion_distance_set.py # LiDAR range accuracy across sequences
│   └── analyze_lidar_association.py    # Compare LiDAR association methods
├── configs/               # ByteTrack tuning profiles used in the tracker sweep
├── tests/                 # pytest suite: geometry, loaders, dataset prep, evaluation
├── docs/assets/           # Figures used in this README
├── outputs/training/kitti_pedestrian/weights/   # Stage 1 fine-tuned checkpoints (best.pt, last.pt)
├── RESULTS.md             # Detailed experiment log
├── requirements.txt
└── requirements-detector.txt
```

---

## Installation

```bash
git clone https://github.com/Vijayscodehub/ML_pedestrian_detection_and_tracking.git
cd ML_pedestrian_detection_and_tracking

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Core: geometry, loaders, tests
pip install -r requirements.txt

# Detector: install PyTorch for your CPU/CUDA first → https://pytorch.org/get-started/locally/
pip install -r requirements-detector.txt   # ultralytics, lap
```

The geometry and evaluation tests need only `requirements.txt`. The full pipeline also needs PyTorch and Ultralytics.

Run the tests:

```bash
python -m pytest -q
```

---

## Usage

### 1. Build YOLO datasets (RGB and depth)

```bash
python scripts/prepare_yolo_dataset.py --kitti-root /path/to/Kitti_dataset_tracking \
    --output datasets/kitti_tracking_pedestrian_clean_rgb --image-kind rgb

python scripts/prepare_yolo_dataset.py --kitti-root /path/to/Kitti_dataset_tracking \
    --output datasets/kitti_tracking_pedestrian_clean_depth --image-kind depth
```

The defaults are `--validation-sequences 0015,0016,0017 --test-sequences 0018,0019,0020`.

### 2. Train the detector

```bash
yolo detect train model=yolo11n.pt \
    data=datasets/kitti_tracking_pedestrian_clean_rgb/dataset.yaml \
    epochs=20 imgsz=640 batch=4 device=cpu \
    project=outputs/training name=kitti_pedestrian_rgb_full
```

### 3. Validate

```bash
yolo detect val model=outputs/training/kitti_pedestrian_rgb_full/weights/best.pt \
    data=datasets/kitti_tracking_pedestrian_clean_rgb/dataset.yaml imgsz=640 batch=4
```

### 4. Detection + LiDAR fusion + tracking on a sequence

```bash
python scripts/run_tracking_sequence.py \
    --kitti-root /path/to/Kitti_dataset_tracking \
    --sequence 0015 \
    --weights outputs/training/kitti_pedestrian_rgb_full/weights/best.pt \
    --start 0 --limit 100 --confidence 0.10 \
    --tracker bytetrack.yaml \
    --output outputs/fused-rgb-lidar
```

This writes annotated frames, `fused_detections.json` and `predictions.txt` to `outputs/fused-rgb-lidar/0015/`.
To try one of the tuned tracker profiles, pass for example `--tracker configs/bytetrack_match_070.yaml`.

### 5. Evaluate tracking (on the same frame interval)

```bash
python scripts/evaluate_tracking.py \
    --kitti-root /path/to/Kitti_dataset_tracking \
    --sequence 0015 \
    --predictions outputs/fused-rgb-lidar/0015/predictions.txt \
    --start 0 --limit 100
```

### 6. Evaluate LiDAR distance accuracy

```bash
# one sequence
python scripts/evaluate_fusion_distance.py --kitti-root /path/to/Kitti_dataset_tracking \
    --sequence 0015 --fused-detections outputs/fused-rgb-lidar/0015/fused_detections.json \
    --output outputs/fused-rgb-lidar/0015/distance_evaluation.json

# several sequences (one sub-folder per sequence under --fused-root)
python scripts/evaluate_fusion_distance_set.py --kitti-root /path/to/Kitti_dataset_tracking \
    --fused-root outputs/fused-rgb-lidar-validation --sequences 0015 0016 0017 \
    --output outputs/fused-rgb-lidar-validation/distance_evaluation.json

# compare alternative LiDAR association methods
python scripts/analyze_lidar_association.py --kitti-root /path/to/Kitti_dataset_tracking \
    --fused-root outputs/fused-rgb-lidar-validation --sequences 0015 0016 0017 \
    --output outputs/fused-rgb-lidar-validation/association_analysis.json
```

### 7. Export LiDAR depth images

```bash
python scripts/generate_depth_images.py --kitti-root /path/to/Kitti_dataset_tracking \
    --sequence 0017 --start 0 --limit 20 --max-depth 80 --output outputs/depth-images
```

### Single frames from the KITTI Object dataset

```bash
python scripts/run_pipeline.py --kitti-root /path/to/data/kitti --split training \
    --start 0 --limit 20 --output outputs
```

---

## Pretrained Weights

| Checkpoint | Input | Val mAP@50 | Size | Where |
| --- | --- | ---: | ---: | --- |
| `kitti_pedestrian/weights/best.pt` (Stage 1) | RGB | 0.564\* | 5.2 MB | committed in this repo under `outputs/training/` |
| `kitti_pedestrian_rgb_full/weights/best.pt` | RGB | 0.509 | 5.2 MB | [GitHub Releases](https://github.com/Vijayscodehub/ML_pedestrian_detection_and_tracking/releases) |
| `kitti_pedestrian_depth_full/weights/best.pt` | LiDAR depth | 0.424 | 5.2 MB | [GitHub Releases](https://github.com/Vijayscodehub/ML_pedestrian_detection_and_tracking/releases) |
| `kitti_pedestrian_rgb_finetune_lr001/weights/best.pt` (**final detector**) | RGB | 0.474 (test) | ~5.2 MB | [GitHub Releases](https://github.com/Vijayscodehub/ML_pedestrian_detection_and_tracking/releases) |

<sub>\* Measured on the earlier Stage 1 validation split, so not directly comparable.</sub>

The `*_rgb_full` and `*_depth_full` results in the tables above can be reproduced with the training command in
[step 2](#2-train-the-detector). The trained checkpoints are also published as GitHub Release assets, so you
don't have to retrain. Download them and place them under `outputs/training/<run>/weights/`.

---

## Method Details

<details>
<summary><b>LiDAR → image projection</b></summary>

For homogeneous Velodyne points $X_v$:

$$
X_c = R_{0,\text{rect}} \, T_{\text{velo}\to\text{cam}} \, X_v, \qquad
\tilde{u} = P_2 \, X_c, \qquad (u, v) = (\tilde{u}_x / \tilde{u}_z,\ \tilde{u}_y / \tilde{u}_z)
$$

Points behind the camera ($z \le 0$) or outside the image bounds are discarded. LiDAR points are never overlaid using raw coordinates.
</details>

<details>
<summary><b>Robust per-box depth</b></summary>

1. Select the projected points whose pixel lies inside the 2D box.
2. Compute the median forward depth $\tilde{z}$ and the MAD.
3. Keep the points with $|z - \tilde{z}| \le \max(0.5\,\text{m},\ 3 \cdot 1.4826 \cdot \text{MAD})$. This rejects background and foreground points that fall inside the box.
4. The camera-frame position is the per-axis median of the kept points. The range is its Euclidean norm.
5. If no points fall inside the box, the result is `None`, which keeps missing depth explicit.
</details>

<details>
<summary><b>Depth image rendering</b></summary>

Each pixel keeps the **nearest** projected LiDAR depth (`np.minimum.at`). The depth is mapped to intensity with
$1 - z / z_{max}$ ($z_{max} = 80$ m) and colorized with OpenCV's TURBO map. Pixels with no LiDAR return stay black.
These images are a detector input, **not** metric ground truth.
</details>

<details>
<summary><b>Tracking evaluation</b></summary>

GT and predictions are matched per frame with IoU ≥ 0.5. MOTA = $1 - (FN + FP + IDSW) / GT$. IDF1 uses a global
GT-ID ↔ track-ID assignment. This is a simplified evaluator, **not** the official KITTI protocol: there are no difficulty
filters, no DontCare suppression and no HOTA.
</details>

---

## Project Status

| Milestone | Status |
| --- | :---: |
| Load KITTI frame (image, LiDAR, calib, labels) | ✅ |
| Calibration projection verified with visual overlay | ✅ |
| YOLO pedestrian detection on image sequences | ✅ |
| Fine-tuned one-class YOLO11n (RGB and depth) | ✅ |
| LiDAR depth / 3D position for every detection with points | ✅ |
| Persistent track IDs across frames (ByteTrack) | ✅ |
| RGB vs depth detector comparison | ✅ |
| Held-out test evaluation of the detector | ✅ |
| LiDAR range / 3D-position accuracy against KITTI labels | ✅ |
| Detection-threshold selection and ByteTrack tuning sweep | ✅ |
| Final held-out end-to-end tracking evaluation | ✅ |
| Tracking comparison: camera-only vs LiDAR-aware association | ⬜ Planned |
| Official KITTI tracking metrics (HOTA, difficulty filters) | ⬜ Planned |

---

## Roadmap / Future Work

- [ ] **Use LiDAR in tracking.** Add 3D position and range to the association cost (Kalman filter in 3D + Hungarian matching), and compare it with 2D-IoU ByteTrack.
- [ ] **Raise detector recall.** Train on a GPU for longer at larger resolution (`imgsz` 1280 for small, distant pedestrians), and try YOLO11s/m.
- [ ] **Early RGB-D fusion.** Feed a 4-channel RGB+depth tensor, or a dual-stream backbone, instead of depth-only images.
- [ ] **Appearance re-identification.** Try Deep SORT / BoT-SORT to reduce fragmentation under occlusion.
- [ ] **Official evaluation.** Use the KITTI difficulty levels, DontCare regions and HOTA (TrackEval) on the held-out test sequences 0018–0020.
- [ ] **Better 3D position.** Range error is already low (0.125 m median), but the median 3D-position error is 0.84 m. Estimate the pedestrian's centre, not the nearest surface, and correct the −0.15 m range bias.
- [ ] **Low-confidence second stage.** Use LiDAR evidence to recover low-score detections (ByteTrack-style).
- [ ] **Reproducibility.** Add config files for the experiments and a demo GIF/video.

---

## Limitations

- Some boxes contain few or no LiDAR points because of sparsity, distance, occlusion or calibration error. These are reported as missing, never as zero.
- The training split is pedestrian-sparse (1,821 boxes) compared with val/test. Most pedestrian-heavy sequences fall in val/test, which limits recall.
- All training ran on a **CPU** for only 20 epochs. The results are a baseline, not a tuned model.
- The tracking evaluator is simplified (see [Method Details](#method-details)). Its numbers are not comparable to the KITTI leaderboard.
- This project is *inspired by* camera–LiDAR fusion and MOT research. It is not a reproduction of a specific paper.

---

## Acknowledgements

- [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/): Geiger, Lenz & Urtasun, *CVPR 2012*
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)
- [ByteTrack](https://github.com/ifzhang/ByteTrack): Zhang et al., *ECCV 2022*

<div align="center"><sub>If this project helps you, consider giving it a ⭐</sub></div>

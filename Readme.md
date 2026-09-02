# Camera-LiDAR Pedestrian Detection and Tracking

This project implements a camera and LiDAR pedestrian-detection pipeline in
Python using the KITTI dataset. ROS is not required.

The system will detect pedestrians in camera images, use calibrated LiDAR
points to estimate their depth and 3D position, fuse the two sensor outputs,
and maintain identities across frames with a multi-object tracker.

## Project Question

Does adding LiDAR depth information to camera-based pedestrian detection
improve pedestrian localization and multi-object tracking on KITTI?

## Planned Pipeline

```text
KITTI camera images
		  |
		  v
YOLO pedestrian detector ---- camera bounding boxes
		  |                              |
		  |                              v
KITTI LiDAR point clouds --> calibration and projection
													|
													v
								 depth / 3D position for each box
													|
													v
											 sensor fusion
													|
													v
									  multi-object tracking
													|
													v
									  positions, IDs, metrics
```

## Is It Implementable Here?

Yes. The implementation can run as an ordinary Python project in this
workspace. It does not need ROS, a robot, live sensors, or real-time sensor
topics. KITTI provides synchronized camera images, Velodyne point clouds,
calibration files, and labels.

The project does require:

- A KITTI dataset download with image, Velodyne, calibration, and label data.
- A Python environment with PyTorch and the listed packages.
- Enough disk space for the dataset and model weights.
- A GPU for practical YOLO inference, although a CPU baseline is possible.

## Recommended Implementation Scope

Build the project in the following order:

1. **KITTI loader**
	Read image, point cloud, calibration, and label files for one frame.
2. **Camera-only baseline**
	Run YOLO and retain the `person` detections.
3. **LiDAR projection**
	Transform Velodyne points into the camera coordinate system and project
	them into the image using KITTI calibration matrices.
4. **Depth estimation**
	Associate projected LiDAR points with each pedestrian bounding box and
	estimate robust depth, for example with the median valid point depth.
5. **Fusion output**
	Store each detection as a structured record containing its box, confidence,
	depth, 3D position, and frame number.
6. **Tracking**
	Start with ByteTrack or a Kalman-filter plus Hungarian-assignment tracker.
	Deep SORT can be added later if appearance-based identity matching is
	needed.
7. **Evaluation and visualization**
	Draw boxes, projected points, depth, and track IDs, then calculate the
	agreed detection and tracking metrics.

## Baselines and Experiments

The minimum useful comparison is:

| Experiment | Camera | LiDAR depth | Tracker |
| --- | --- | --- | --- |
| A: baseline | YOLO | No | ByteTrack |
| B: fused | YOLO | Yes | ByteTrack |

Optional extensions are a Kalman/Hungarian tracker comparison, Deep SORT,
and a detector that receives an RGB-depth representation instead of using
LiDAR only after 2D detection.

## Metrics

Detection and tracking should be evaluated separately:

- Detection: precision, recall, pedestrian AP or mAP, and inference speed.
- Localization: depth or 3D-position error where KITTI ground truth permits.
- Tracking: MOTA, IDF1, ID switches, false positives, and track fragmentation.

The same KITTI frame split and pedestrian-size/occlusion rules must be used
for both experiments. Results should include the camera-only baseline, not
only the fused system.

## Suggested Repository Structure

```text
pedestrian_detection/
├── README.md
├── requirements.txt
├── configs/
│   └── kitti.yaml
├── src/
│   ├── data/kitti.py
│   ├── detection/yolo_detector.py
│   ├── geometry/calibration.py
│   ├── fusion/lidar_camera.py
│   ├── tracking/bytetrack_tracker.py
│   ├── evaluation/metrics.py
│   └── visualization.py
├── scripts/
│   ├── run_detection.py
│   ├── run_fusion_tracking.py
│   └── evaluate.py
└── tests/
	 ├── test_calibration.py
	 └── test_lidar_projection.py
```

The exact structure can be simplified during the first implementation. The
important boundary is to keep dataset loading, geometry, detection, fusion,
tracking, and evaluation independently testable.

## Python Packages

The planned dependencies are:

```text
numpy
opencv-python
torch
ultralytics
open3d
filterpy
scipy
matplotlib
pytest
```

`open3d` and `filterpy` are optional: NumPy can handle the initial point-cloud
operations, and the first tracker can use an existing ByteTrack package.
Dependencies should be pinned in `requirements.txt` once the environment and
chosen tracker implementation are confirmed.

## KITTI Files

The loader is expected to work with the KITTI object-detection layout:

```text
data/kitti/
├── training/
│   ├── image_2/
│   ├── velodyne/
│   ├── calib/
│   └── label_2/
└── testing/
	 ├── image_2/
	 ├── velodyne/
	 └── calib/
```

KITTI calibration is essential. LiDAR points must not be overlaid on images
using pixel coordinates directly; they must first be transformed with the
Velodyne-to-camera extrinsic matrix and projected with the camera projection
matrix. Points behind the camera or outside the image are discarded.

## Academic Positioning

This is an implementation inspired by related camera-LiDAR fusion and
multi-object-tracking research. It is not a reproduction of one paper unless
the selected paper, detector, tracker, data split, and evaluation protocol
are matched exactly. The report should state clearly which components are
implemented from prior work and which are project modifications.

## Definition of Done

- One KITTI frame loads successfully with all required sensor files.
- Calibration projection is verified with a visual overlay.
- YOLO detects pedestrians on a short image sequence.
- LiDAR depth is estimated for detections with valid points.
- Track IDs persist over consecutive frames.
- Camera-only and fused experiments produce comparable results.
- Evaluation results and example visualizations are saved reproducibly.

## How to Run

From a terminal:

```bash
cd /home/qtg6528/AI
source .venv/bin/activate
cd pedestrian_detection
python -m pip install numpy opencv-python pytest
```

Install PyTorch for your machine from the official PyTorch selector, then
install the detector package:

```bash
python -m pip install ultralytics
```

The same detector dependency is listed separately in
`requirements-detector.txt` because PyTorch installation depends on whether
the machine should use CPU or a particular CUDA version. The lightweight
geometry tests only need `requirements.txt`.

Run the tests:

```bash
python -m pytest -q
```

Run a short KITTI sequence:

```bash
python scripts/run_pipeline.py \
	--kitti-root /path/to/data/kitti \
	--split training \
	--start 0 \
	--limit 20 \
	--output outputs
```

Run a continuous KITTI Tracking sequence after extracting the Tracking image,
Velodyne, calibration, and label archives:

```bash
python scripts/run_tracking_sequence.py \
	--kitti-root /path/to/Kitti_dataset_tracking \
	--sequence 0000 \
	--weights outputs/training/kitti_pedestrian_rgb_full/weights/best.pt \
	--start 0 \
	--limit 20 \
	--confidence 0.10 \
	--output outputs/tracking-baseline
```

Generate camera-aligned, colorized LiDAR depth images for the depth-detector
experiment:

```bash
python scripts/generate_depth_images.py \
	--kitti-root /path/to/Kitti_dataset_tracking \
	--sequence 0017 \
	--start 0 \
	--limit 20 \
	--output outputs/depth-images
```

Each image retains the nearest valid LiDAR depth at a camera pixel and leaves
pixels with no projected LiDAR point black.

This writes annotated frames, a `predictions.txt` tracking file, and a
`fused_detections.json` file to
`outputs/tracking-baseline/0000/`. Evaluate exactly the same frame interval:

```bash
python scripts/evaluate_tracking.py \
	--kitti-root /path/to/Kitti_dataset_tracking \
	--sequence 0000 \
	--predictions outputs/tracking-baseline/0000/predictions.txt \
	--start 0 \
	--limit 20
```

The evaluator reports a baseline MOTA and IDF1 using IoU $0.5$ matching for all
KITTI `Pedestrian` labels in the selected frames. It is not the official KITTI
benchmark protocol: it does not yet apply KITTI difficulty filters, DontCare
suppression, or HOTA evaluation.

The first YOLO run downloads the selected weights, such as `yolo11n.pt`, if
they are not already present. The script processes camera image `image_2`,
projects the matching Velodyne cloud, estimates depth for each detected
person, tracks detections with ByteTrack, and writes annotated images to
`outputs/`.

`fused_detections.json` contains a metric range in meters, camera-frame 3D
position, and the number of retained LiDAR points for every 2D detection.
The range is estimated from raw Velodyne points after calibration projection;
it is not derived from the rendered depth images.

To run only the geometry tests without the detector, NumPy and PyTest are
enough. To run the complete pipeline, OpenCV, PyTorch, and Ultralytics are
also required.

## Important Limitations

Some pedestrian boxes may contain few or no LiDAR points because of sparse
sampling, occlusion, distance, or calibration errors. The implementation must
represent missing depth explicitly rather than silently treating it as zero.
KITTI labels and YOLO detections also use different conventions, so conversion
and filtering rules need to be documented in the evaluation script.

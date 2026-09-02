from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pedestrian_pipeline.training import prepare_kitti_tracking_yolo_dataset


def test_preparation_converts_pedestrian_boxes_and_preserves_sequence_split(tmp_path: Path) -> None:
    image_root = tmp_path / "data_tracking_image_2" / "training" / "image_02"
    label_root = tmp_path / "data_tracking_label_2" / "training" / "label_02"
    for sequence in ("0000", "0001"):
        image_dir = image_root / sequence
        image_dir.mkdir(parents=True)
        assert cv2.imwrite(str(image_dir / "000000.png"), np.zeros((100, 200, 3), dtype=np.uint8))
    label_root.mkdir(parents=True)
    (label_root / "0000.txt").write_text(
        "0 1 Pedestrian 0 0 0 20 10 120 60\n"
        "0 2 Cyclist 0 0 0 0 0 20 20\n",
        encoding="utf-8",
    )
    (label_root / "0001.txt").write_text("", encoding="utf-8")
    output_root = tmp_path / "yolo"

    summary = prepare_kitti_tracking_yolo_dataset(tmp_path, output_root, {"0001"})

    assert summary.training_images == 1
    assert summary.validation_images == 1
    assert summary.pedestrian_labels == 1
    assert (output_root / "images" / "train" / "0000_000000.png").exists()
    assert (output_root / "images" / "val" / "0001_000000.png").exists()
    assert (output_root / "labels" / "train" / "0000_000000.txt").read_text(encoding="utf-8") == "0 0.350000 0.350000 0.500000 0.500000\n"
    assert (output_root / "labels" / "val" / "0001_000000.txt").read_text(encoding="utf-8") == ""


def test_preparation_writes_depth_images_with_clean_test_split(tmp_path: Path) -> None:
    image_root = tmp_path / "data_tracking_image_2" / "training" / "image_02"
    lidar_root = tmp_path / "data_tracking_velodyne" / "training" / "velodyne"
    calibration_root = tmp_path / "data_tracking_calib" / "training" / "calib"
    label_root = tmp_path / "data_tracking_label_2" / "training" / "label_02"
    calibration_root.mkdir(parents=True)
    label_root.mkdir(parents=True)
    calibration = (
        "P2: 1 0 0 0 0 1 0 0 0 0 1 0\n"
        "R0_rect: 1 0 0 0 1 0 0 0 1\n"
        "Tr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0\n"
    )
    for sequence in ("0000", "0001", "0002"):
        image_dir = image_root / sequence
        lidar_dir = lidar_root / sequence
        image_dir.mkdir(parents=True)
        lidar_dir.mkdir(parents=True)
        assert cv2.imwrite(str(image_dir / "000000.png"), np.zeros((100, 200, 3), dtype=np.uint8))
        np.array([[20, 10, 10, 1]], dtype=np.float32).tofile(lidar_dir / "000000.bin")
        (calibration_root / f"{sequence}.txt").write_text(calibration, encoding="utf-8")
        (label_root / f"{sequence}.txt").write_text(
            "0 1 Pedestrian 0 0 0 0 0 30 30\n", encoding="utf-8"
        )
    output_root = tmp_path / "depth-yolo"

    summary = prepare_kitti_tracking_yolo_dataset(
        tmp_path,
        output_root,
        {"0001"},
        test_sequences={"0002"},
        image_kind="depth",
    )

    assert (summary.training_images, summary.validation_images, summary.test_images) == (1, 1, 1)
    image = cv2.imread(str(output_root / "images" / "test" / "0002_000000.png"))
    assert image is not None
    assert image.shape == (100, 200, 3)
    assert np.any(image != 0)
    expected_label = "0 0.075000 0.150000 0.150000 0.300000\n"
    assert (output_root / "labels" / "train" / "0000_000000.txt").read_text(encoding="utf-8") == expected_label
    assert (output_root / "labels" / "test" / "0002_000000.txt").read_text(encoding="utf-8") == expected_label
    assert "test: images/test\n" in summary.config_path.read_text(encoding="utf-8")
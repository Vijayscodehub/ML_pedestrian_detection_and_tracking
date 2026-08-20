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
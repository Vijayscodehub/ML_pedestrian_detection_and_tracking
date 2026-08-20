from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pedestrian_pipeline.kitti import KittiTrackingSequence


def test_tracking_sequence_loads_archive_extraction_layout(tmp_path: Path) -> None:
    image_dir = tmp_path / "data_tracking_image_2" / "training" / "image_02" / "0000"
    lidar_dir = tmp_path / "data_tracking_velodyne" / "training" / "velodyne" / "0000"
    calib_dir = tmp_path / "data_tracking_calib" / "training" / "calib"
    label_dir = tmp_path / "data_tracking_label_2" / "training" / "label_02"
    for directory in (image_dir, lidar_dir, calib_dir, label_dir):
        directory.mkdir(parents=True)

    assert cv2.imwrite(str(image_dir / "000000.png"), np.zeros((10, 20, 3), dtype=np.uint8))
    np.array([[1.0, 2.0, 3.0, 0.5]], dtype=np.float32).tofile(lidar_dir / "000000.bin")
    (calib_dir / "0000.txt").write_text(
        "P2: 1 0 0 0 0 1 0 0 0 0 1 0\n"
        "R_rect 1 0 0 0 1 0 0 0 1\n"
        "Tr_velo_cam 1 0 0 0 0 1 0 0 0 0 1 0\n",
        encoding="utf-8",
    )
    (label_dir / "0000.txt").write_text("0 3 Pedestrian 0 0 0 1 2 3 4 0 0 0 0 0 0 0\n", encoding="utf-8")

    sequence = KittiTrackingSequence(tmp_path, "0")

    frame = sequence[0]
    assert len(sequence) == 1
    assert frame.frame_id == "000000"
    assert frame.lidar.shape == (1, 4)
    assert frame.labels == ["0 3 Pedestrian 0 0 0 1 2 3 4 0 0 0 0 0 0 0"]
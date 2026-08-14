"""Validate accepted videos, settings, and per-frame YOLO segmentation labels."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def validate_video(path: Path, expected_frames: int, width: int, height: int) -> None:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"could not open {path}")
    try:
        actual_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if (actual_width, actual_height, actual_frames) != (width, height, expected_frames):
        raise ValueError(
            f"unexpected video metadata for {path}. "
            f"Got {actual_width}x{actual_height} and {actual_frames} frames."
        )


def validate_labels(labels_dir: Path, expected_frames: int) -> None:
    labels = sorted(labels_dir.glob("frame_*.txt"))
    expected_names = [f"frame_{index:06d}.txt" for index in range(expected_frames)]
    if [path.name for path in labels] != expected_names:
        raise ValueError(f"label sequence is incomplete or misnumbered in {labels_dir}")

    for path in labels:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            values = line.split()
            if not values:
                continue
            if values[0] != "0":
                raise ValueError(f"unexpected class in {path} at line {line_number}")
            coordinates = [float(value) for value in values[1:]]
            if len(coordinates) < 6 or len(coordinates) % 2:
                raise ValueError(f"invalid polygon in {path} at line {line_number}")
            if any(value < 0.0 or value > 1.0 for value in coordinates):
                raise ValueError(f"coordinate outside [0, 1] in {path} at line {line_number}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    rows = read_manifest(root / "manifests" / "accepted_runs.csv")
    for row in rows:
        video_id = int(row["video_id"])
        frames = int(row["source_frames"])
        source_width = int(row["source_width"])
        source_height = int(row["source_height"])
        source_path = root / row["source_video"]
        viewer_path = root / row["viewer_video"]
        settings_path = root / row["settings_file"]
        labels_dir = root / row["yolo_dir"] / "labels"

        validate_video(source_path, frames, source_width, source_height)
        validate_video(viewer_path, frames, source_width, source_height)
        validate_labels(labels_dir, frames)
        json.loads(settings_path.read_text(encoding="utf-8"))
        print(f"video {video_id}. validated {frames} frames and labels")


if __name__ == "__main__":
    main()

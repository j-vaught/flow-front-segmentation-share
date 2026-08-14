"""Reconstruct processing-resolution JPEG frames for the committed YOLO labels."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video",
        type=int,
        action="append",
        default=None,
        help="video identifier to extract; repeat to select multiple videos",
    )
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def extract_run(root: Path, row: dict[str, str], quality: int, overwrite: bool) -> None:
    video_id = int(row["video_id"])
    source_path = root / row["source_video"]
    yolo_dir = root / row["yolo_dir"]
    labels_dir = yolo_dir / "labels"
    images_dir = yolo_dir / "images"
    expected_frames = int(row["source_frames"])
    processing_size = (int(row["processing_width"]), int(row["processing_height"]))

    labels = sorted(labels_dir.glob("frame_*.txt"))
    if len(labels) != expected_frames:
        raise ValueError(
            f"video {video_id} has {len(labels)} labels but the manifest expects {expected_frames}"
        )

    images_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        raise OSError(f"could not open {source_path}")

    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index >= expected_frames:
                raise ValueError(f"video {video_id} contains more frames than declared")
            output_path = images_dir / f"frame_{frame_index:06d}.jpg"
            if overwrite or not output_path.exists():
                resized = cv2.resize(frame, processing_size, interpolation=cv2.INTER_AREA)
                written = cv2.imwrite(
                    str(output_path),
                    resized,
                    [cv2.IMWRITE_JPEG_QUALITY, quality],
                )
                if not written:
                    raise OSError(f"could not write {output_path}")
            frame_index += 1
    finally:
        capture.release()

    if frame_index != expected_frames:
        raise ValueError(
            f"video {video_id} yielded {frame_index} frames but the manifest expects "
            f"{expected_frames}"
        )
    print(f"video {video_id}. {frame_index} frames available in {images_dir}")


def main() -> None:
    args = parse_args()
    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError("JPEG quality must be between 1 and 100")

    root = Path(__file__).resolve().parents[1]
    rows = read_manifest(root / "manifests" / "accepted_runs.csv")
    selected = set(args.video) if args.video else None
    for row in rows:
        video_id = int(row["video_id"])
        if selected is None or video_id in selected:
            extract_run(root, row, args.jpeg_quality, args.overwrite)


if __name__ == "__main__":
    main()

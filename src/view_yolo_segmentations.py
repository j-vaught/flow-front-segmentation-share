"""Render YOLO segmentation polygons over their corresponding video frames."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

SEGMENTATION_BGR = np.array([255, 128, 0], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--source-video", type=Path, default=None)
    parser.add_argument("--alpha", type=float, default=0.45)
    return parser.parse_args()


def read_polygons(label_path: Path, width: int, height: int) -> list[np.ndarray]:
    polygons = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if not values:
            continue
        coordinates = np.asarray(values[1:], dtype=np.float64).reshape(-1, 2)
        coordinates[:, 0] *= width
        coordinates[:, 1] *= height
        points = np.rint(coordinates).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        if len(points) >= 3:
            polygons.append(points)
    return polygons


def render_segmentation(
    frame: np.ndarray,
    polygons: list[np.ndarray],
    alpha: float,
) -> np.ndarray:
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    if polygons:
        cv2.fillPoly(mask, polygons, 255)
    output = frame.astype(np.float32)
    selected = mask.astype(bool)
    output[selected] = (1.0 - alpha) * output[selected] + alpha * SEGMENTATION_BGR
    output = output.astype(np.uint8)
    if polygons:
        cv2.polylines(output, polygons, isClosed=True, color=(255, 128, 0), thickness=1)
    return output


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")

    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    labels = sorted((args.dataset / "labels").glob("*.txt"))
    if not labels:
        raise ValueError("YOLO export contains no label files")

    capture = None
    images = []
    if args.source_video is not None:
        capture = cv2.VideoCapture(str(args.source_video))
        if not capture.isOpened():
            raise OSError(f"could not open source video {args.source_video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count != len(labels):
            raise ValueError(
                f"source video has {frame_count} frames but YOLO export has {len(labels)} labels"
            )
    else:
        fps = float(settings["source"]["fps"])
        images = sorted((args.dataset / "images").glob("*.jpg"))
        if [path.stem for path in images] != [path.stem for path in labels]:
            raise ValueError("YOLO images and labels must have matching frame names")
        first = cv2.imread(str(images[0]))
        if first is None:
            raise OSError(f"could not read {images[0]}")
        height, width = first.shape[:2]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:.8g}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            str(args.output),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for frame_index, label_path in enumerate(labels):
            if capture is not None:
                ok, frame = capture.read()
                if not ok:
                    raise OSError(f"could not read source frame {frame_index}")
            else:
                frame = cv2.imread(str(images[frame_index]))
                if frame is None or frame.shape[:2] != (height, width):
                    raise OSError(f"could not read consistent frame {images[frame_index]}")
            polygons = read_polygons(label_path, width, height)
            rendered = render_segmentation(frame, polygons, args.alpha)
            if encoder.stdin is None:
                raise BrokenPipeError("ffmpeg input pipe is unavailable")
            encoder.stdin.write(rendered.tobytes())
    finally:
        if capture is not None:
            capture.release()
        if encoder.stdin is not None:
            encoder.stdin.close()

    return_code = encoder.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, encoder.args)


if __name__ == "__main__":
    main()

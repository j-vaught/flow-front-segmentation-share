"""Run wet-area detection and write an overlay, area data, and area plot."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from wetdet import WetDetector

BLUE = np.array([255, 128, 0], np.float32)
TEMPORARY = np.array([64, 46, 204], np.float32)
TEAL_BGR = np.array([77, 65, 31], np.uint8)
LIGHT_ROSE_BGR = np.array([173, 163, 242], np.uint8)
ROSE_BGR = np.array([64, 46, 204], np.uint8)
GARNET_BGR = np.array([10, 0, 115], np.uint8)
GRASS_BGR = np.array([24, 211, 206], np.uint8)
MID_GREEN_BGR = np.array([20, 149, 135], np.uint8)
DARK_GREEN_BGR = np.array([7, 87, 64], np.uint8)
TIMING_PROFILES = {
    "zero-frame": (0.0, 0.0),
    "fast": (0.08, 0.35),
    "slow": (0.18, 0.90),
}


def parse_roi_insets(value: str) -> tuple[int, int, int, int]:
    try:
        insets = tuple(int(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("ROI insets must be integers") from error
    if len(insets) != 4 or any(inset < 0 for inset in insets):
        raise argparse.ArgumentTypeError(
            "ROI insets must be four nonnegative values ordered left,top,right,bottom"
        )
    return insets


def resolve_delays(
    timing_profile: str,
    near_delay: float | None,
    seed_delay: float | None,
) -> tuple[float, float]:
    profile_near, profile_seed = TIMING_PROFILES[timing_profile]
    resolved_near = profile_near if near_delay is None else near_delay
    resolved_seed = profile_seed if seed_delay is None else seed_delay
    if resolved_near < 0 or resolved_seed < 0:
        raise ValueError("detection delays cannot be negative")
    return resolved_near, resolved_seed


def render_difference_panel(
    normalized_difference: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    darkening_sigma = np.maximum(-normalized_difference, 0.0)
    panel = np.empty((*darkening_sigma.shape, 3), dtype=np.uint8)
    panel[:] = TEAL_BGR
    panel[(darkening_sigma >= 18.0) & (darkening_sigma < 19.0)] = LIGHT_ROSE_BGR
    panel[(darkening_sigma >= 19.0) & (darkening_sigma < 20.0)] = ROSE_BGR
    panel[(darkening_sigma >= 20.0) & (darkening_sigma < 21.0)] = GARNET_BGR
    panel[(darkening_sigma >= 21.0) & (darkening_sigma < 22.0)] = GRASS_BGR
    panel[(darkening_sigma >= 22.0) & (darkening_sigma < 24.0)] = MID_GREEN_BGR
    panel[darkening_sigma >= 24.0] = DARK_GREEN_BGR
    panel[~valid_mask] = (32, 32, 32)
    return panel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("overlay", type=Path)
    parser.add_argument("chart", type=Path)
    parser.add_argument("processing_width", type=int)
    parser.add_argument("calibration_frames", type=int)
    parser.add_argument("write_stride", type=int)
    parser.add_argument("output_fps_multiplier", type=float)
    parser.add_argument("--k-strong", type=float, default=21.0)
    parser.add_argument("--k-weak", type=float, default=18.0)
    parser.add_argument("--final-human-limiter-coco", type=Path, default=None)
    parser.add_argument("--final-human-frame-name", default=None)
    parser.add_argument("--final-human-category", default="Wet")
    parser.add_argument("--rolling-reference-half-life-s", type=float, default=None)
    parser.add_argument(
        "--timing-profile",
        choices=tuple(TIMING_PROFILES),
        default="fast",
        help="zero-frame uses 0/0 s; fast uses 0.08/0.35 s; slow uses 0.18/0.90 s",
    )
    parser.add_argument("--near-delay", type=float, default=None)
    parser.add_argument("--seed-delay", type=float, default=None)
    parser.add_argument("--light-settle-time", type=float, default=0.5)
    parser.add_argument("--connectivity", type=int, choices=(4, 8), default=4)
    parser.add_argument("--min-component-pixels", type=int, default=25)
    parser.add_argument(
        "--history-mode",
        choices=("immediate", "join-main", "consecutive"),
        default="immediate",
    )
    parser.add_argument("--confirmation-frames", type=int, default=20)
    parser.add_argument("--combine-history-overlay", action="store_true")
    parser.add_argument("--yolo-export-dir", type=Path, default=None)
    parser.add_argument("--settings-output", type=Path, default=None)
    parser.add_argument(
        "--roi-insets",
        type=parse_roi_insets,
        default=(0, 0, 0, 0),
        metavar="LEFT,TOP,RIGHT,BOTTOM",
    )
    return parser.parse_args()


def mask_to_yolo_lines(mask: np.ndarray, class_id: int = 0) -> list[str]:
    """Convert disconnected binary-mask regions to YOLO segmentation polygons."""
    height, width = mask.shape
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    lines = []
    for contour in contours:
        points = contour.reshape(-1, 2)
        if len(points) < 3 or cv2.contourArea(contour) <= 0:
            continue
        normalized = points.astype(np.float64)
        normalized[:, 0] /= width
        normalized[:, 1] /= height
        coordinates = " ".join(f"{value:.6f}" for value in normalized.ravel())
        lines.append(f"{class_id} {coordinates}")
    return lines


def load_final_human_limiter(
    coco_path: Path,
    source_stem: str,
    source_size: tuple[int, int],
    processing_size: tuple[int, int],
    category_name: str = "Wet",
    exclusion_category_name: str = "Dry",
    frame_name: str | None = None,
) -> tuple[np.ndarray, dict]:
    """Load the last matching human COCO mask as a processing-space limiter."""
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    images = coco.get("images", [])
    if frame_name is None:
        prefix = f"{source_stem}__frame_"
        matches = [image for image in images if str(image.get("file_name", "")).startswith(prefix)]
        if not matches:
            raise ValueError(f"COCO data contains no frames for {source_stem}")

        def frame_number(image: dict) -> int:
            match = re.search(r"__frame_(\d+)", str(image["file_name"]))
            if match is None:
                raise ValueError(f"could not parse frame number from {image['file_name']}")
            return int(match.group(1))

        selected_image = max(matches, key=frame_number)
    else:
        matches = [image for image in images if image.get("file_name") == frame_name]
        if len(matches) != 1:
            raise ValueError(f"expected one COCO image named {frame_name}, found {len(matches)}")
        selected_image = matches[0]

    source_width, source_height = source_size
    if (selected_image.get("width"), selected_image.get("height")) != source_size:
        raise ValueError(
            "human annotation dimensions do not match the source video. "
            f"Annotation is {selected_image.get('width')}x{selected_image.get('height')} and "
            f"the source is {source_width}x{source_height}."
        )

    included_category_ids = {
        category["id"]
        for category in coco.get("categories", [])
        if str(category.get("name", "")).casefold() == category_name.casefold()
    }
    if not included_category_ids:
        raise ValueError(f"COCO data contains no category named {category_name}")
    excluded_category_ids = {
        category["id"]
        for category in coco.get("categories", [])
        if str(category.get("name", "")).casefold() == exclusion_category_name.casefold()
    }

    included_annotations = [
        annotation
        for annotation in coco.get("annotations", [])
        if annotation.get("image_id") == selected_image.get("id")
        and annotation.get("category_id") in included_category_ids
    ]
    if not included_annotations:
        raise ValueError(
            f"COCO frame {selected_image['file_name']} has no {category_name} annotations"
        )
    excluded_annotations = [
        annotation
        for annotation in coco.get("annotations", [])
        if annotation.get("image_id") == selected_image.get("id")
        and annotation.get("category_id") in excluded_category_ids
    ]

    source_mask = np.zeros((source_height, source_width), dtype=np.uint8)
    polygon_counts = {"included": 0, "excluded": 0}

    def fill_annotations(annotations: list[dict], value: int, count_key: str) -> None:
        for annotation in annotations:
            segmentation = annotation.get("segmentation")
            if not isinstance(segmentation, list):
                raise ValueError("RLE human annotations are not supported by this limiter")
            polygons = (
                segmentation
                if segmentation and isinstance(segmentation[0], list)
                else [segmentation]
            )
            for polygon in polygons:
                coordinates = np.asarray(polygon, dtype=np.float64)
                if coordinates.size < 6 or coordinates.size % 2:
                    raise ValueError("human annotation contains an invalid polygon")
                points = np.rint(coordinates.reshape(-1, 2)).astype(np.int32)
                points[:, 0] = np.clip(points[:, 0], 0, source_width - 1)
                points[:, 1] = np.clip(points[:, 1], 0, source_height - 1)
                cv2.fillPoly(source_mask, [points], value)
                polygon_counts[count_key] += 1

    fill_annotations(included_annotations, 1, "included")
    fill_annotations(excluded_annotations, 0, "excluded")

    processing_mask = cv2.resize(
        source_mask,
        processing_size,
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    if not processing_mask.any():
        raise ValueError("human annotation limiter is empty after resizing")

    metadata = {
        "coco_path": str(coco_path.resolve()),
        "image_name": selected_image["file_name"],
        "image_id": selected_image["id"],
        "category": category_name,
        "annotation_count": len(included_annotations),
        "polygon_count": polygon_counts["included"],
        "exclusion_category": exclusion_category_name,
        "excluded_annotation_count": len(excluded_annotations),
        "excluded_polygon_count": polygon_counts["excluded"],
        "source_mask_fraction": float(source_mask.mean()),
        "processing_mask_fraction": float(processing_mask.mean()),
        "behavior": "hard spatial ceiling; Dry polygons are subtracted from the final Wet mask",
    }
    return processing_mask, metadata


def write_yolo_frame(
    export_dir: Path,
    frame_index: int,
    frame: np.ndarray,
    mask: np.ndarray,
) -> None:
    stem = f"frame_{frame_index:06d}"
    image_path = export_dir / "images" / f"{stem}.jpg"
    label_path = export_dir / "labels" / f"{stem}.txt"
    if not cv2.imwrite(str(image_path), frame):
        raise OSError(f"could not write YOLO frame {image_path}")
    lines = mask_to_yolo_lines(mask)
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_run_settings(
    path: Path,
    args: argparse.Namespace,
    detector: WetDetector,
    source_metadata: dict,
    derived_metadata: dict,
) -> None:
    settings = {
        "command": [sys.executable, *sys.argv],
        "source": source_metadata,
        "outputs": {
            "overlay_video": str(args.overlay.resolve()),
            "area_plot": str(args.chart.resolve()),
            "area_csv": str(args.chart.with_suffix(".csv").resolve()),
            "yolo_export_dir": (
                str(args.yolo_export_dir.resolve()) if args.yolo_export_dir else None
            ),
        },
        "processing": {
            "reference": (
                "first frame AND dry-pixel rolling reference"
                if detector.rolling_reference_half_life_s is not None
                else "first frame"
            ),
            "rolling_reference_half_life_seconds": detector.rolling_reference_half_life_s,
            "rolling_reference_update_rule": (
                "update only valid pixels that are not weak candidates, temporary, or confirmed wet"
                if detector.rolling_reference_half_life_s is not None
                else None
            ),
            "processing_width": args.processing_width,
            "processing_height": derived_metadata["processing_height"],
            "calibration_frames": args.calibration_frames,
            "spatial_blur_sigma": detector.smooth_sigma,
            "sigma_floor": detector.sigma_floor,
            "write_stride": args.write_stride,
            "output_fps_multiplier": args.output_fps_multiplier,
            "median_calibrated_sigma": derived_metadata["median_sigma"],
        },
        "detection": {
            "weak_threshold_sigma": detector.kW,
            "strong_threshold_sigma": detector.kS,
            "timing_profile": args.timing_profile,
            "near_delay_seconds": detector.t_near,
            "seed_delay_seconds": detector.t_far,
            "evidence_cap": detector.e_cap,
            "evidence_decay": detector.decay,
            "connectivity": detector.connectivity,
            "minimum_component_pixels": detector.min_speck,
            "component_filter_order": "hysteresis, size filter, 5x5 closing",
            "closing_kernel": [5, 5],
            "roi_insets_left_top_right_bottom": list(detector.roi_insets),
        },
        "lighting_correction": {
            "method": "robust whole-image frame-to-frame low-frequency correction",
            "event_fraction": detector.light_event_frac,
            "change_floor_log_luminance": detector.light_change_floor,
            "inlier_sigma": detector.light_inlier_sigma,
            "inlier_floor": detector.light_inlier_floor,
            "settle_time_seconds": detector.light_settle_time,
            "event_behavior": (
                "pause accumulated evidence; retain corrected local detections when "
                "their novel coverage is below the event fraction"
            ),
        },
        "history": {
            "mode": detector.history_mode,
            "confirmation_frames": detector.confirmation_frames,
            "overlay_combines_confirmed_and_temporary": args.combine_history_overlay,
        },
        "human_final_limiter": derived_metadata["human_final_limiter"],
        "yolo_segmentation": {
            "enabled": args.yolo_export_dir is not None,
            "class_id": 0,
            "class_name": "wet",
            "mask_source": "confirmed OR temporary displayed mask",
            "polygon_retrieval": "external contours with simple chain approximation",
            "coordinates": "normalized x/y pairs",
            "frame_count": derived_metadata["processed_frames"],
            "image_format": "JPEG",
            "image_size": [
                args.processing_width,
                derived_metadata["processing_height"],
            ],
            "dataset_split": "unsplit; data.yaml references all frames for train and val",
        },
        "video_encoding": {
            "codec": "libx264",
            "preset": "veryfast",
            "crf": 22,
            "pixel_format": "yuv420p",
            "output_fps": derived_metadata["output_fps"],
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


def render(
    frame,
    wet,
    tentative,
    normalized_difference,
    valid_mask,
    elapsed_s,
    light_event,
    combine_history_overlay,
):
    overlay = frame.astype(np.float32)
    displayed = wet | tentative
    if combine_history_overlay:
        overlay[displayed] = 0.55 * overlay[displayed] + 0.45 * BLUE
    else:
        overlay[tentative] = 0.55 * overlay[tentative] + 0.45 * TEMPORARY
        overlay[wet] = 0.55 * overlay[wet] + 0.45 * BLUE
    overlay = overlay.astype(np.uint8)
    contours, _ = cv2.findContours(
        (displayed if combine_history_overlay else wet).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(overlay, contours, -1, (0, 255, 255), 1)
    if not combine_history_overlay:
        temporary_contours, _ = cv2.findContours(
            tentative.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(overlay, temporary_contours, -1, (64, 46, 204), 1)

    difference_panel = render_difference_panel(normalized_difference, valid_mask)
    roi_contours, _ = cv2.findContours(
        valid_mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(overlay, roi_contours, -1, (255, 255, 255), 1)
    cv2.drawContours(difference_panel, roi_contours, -1, (255, 255, 255), 1)
    wet_percent = 100 * wet.mean()
    temporary_percent = 100 * tentative.mean()
    event_label = "   [WHOLE-IMAGE LIGHTING CHANGE]" if light_event else ""
    overlay_label = (
        f"t={elapsed_s:6.1f}s   wet shown {100 * displayed.mean():5.2f}%{event_label}"
        if combine_history_overlay
        else f"t={elapsed_s:6.1f}s   confirmed {wet_percent:5.2f}%   "
        f"temporary {temporary_percent:5.2f}%{event_label}"
    )
    labels = (
        (overlay, overlay_label),
        (
            difference_panel,
            "darkening / sigma  (teal <18; red 18-<21; green >=21)",
        ),
    )
    for image, label in labels:
        cv2.putText(
            image,
            label,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            label,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return np.hstack([overlay, difference_panel])


def write_area_outputs(chart_path, times, percentages, light_events):
    data_path = chart_path.with_suffix(".csv")
    with data_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time_s", "wetted_area_percent", "area_change_percent", "light_event"))
        previous = percentages[0]
        for elapsed_s, percentage, light_event in zip(
            times,
            percentages,
            light_events,
            strict=True,
        ):
            writer.writerow(
                (
                    f"{elapsed_s:.9g}",
                    f"{percentage:.9g}",
                    f"{percentage - previous:.9g}",
                    int(light_event),
                )
            )
            previous = percentage

    if chart_path.suffix.lower() not in {".png", ".pdf", ".svg"}:
        raise ValueError("chart output must use a .png, .pdf, or .svg extension")

    plot_source = Path(__file__).with_name("area_plot.typ")
    command = [
        "typst",
        "compile",
        "--root",
        "/",
        "--input",
        f"data={data_path.resolve()}",
        str(plot_source),
        str(chart_path),
    ]
    subprocess.run(command, check=True)
    return data_path


def main() -> None:
    args = parse_args()
    if args.processing_width <= 0:
        raise ValueError("processing_width must be positive")
    if args.calibration_frames <= 0:
        raise ValueError("calibration_frames must be positive")
    if args.write_stride <= 0:
        raise ValueError("write_stride must be positive")
    if not 0 < args.k_weak < args.k_strong:
        raise ValueError("thresholds must satisfy 0 < k_weak < k_strong")
    if args.final_human_frame_name is not None and args.final_human_limiter_coco is None:
        raise ValueError("a final human frame name requires a COCO limiter")
    if args.rolling_reference_half_life_s is not None and args.rolling_reference_half_life_s <= 0:
        raise ValueError("rolling reference half-life must be positive")
    if args.light_settle_time < 0:
        raise ValueError("light_settle_time cannot be negative")
    if args.min_component_pixels <= 0:
        raise ValueError("minimum component size must be positive")
    if args.confirmation_frames <= 0:
        raise ValueError("confirmation frames must be positive")
    near_delay, seed_delay = resolve_delays(
        args.timing_profile,
        args.near_delay,
        args.seed_delay,
    )

    capture = cv2.VideoCapture(str(args.source))
    if not capture.isOpened():
        raise OSError(f"could not open video {args.source}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or width <= 0 or height <= 0:
        raise ValueError("video has invalid frame rate or dimensions")

    scale = args.processing_width / width
    processing_height = int(round(height * scale / 2)) * 2
    processing_size = (args.processing_width, processing_height)

    detector = WetDetector(
        fps=fps,
        k_strong=args.k_strong,
        k_weak=args.k_weak,
        rolling_reference_half_life_s=args.rolling_reference_half_life_s,
        t_near=near_delay,
        t_far=seed_delay,
        light_settle_time=args.light_settle_time,
        min_speck_px=args.min_component_pixels,
        connectivity=args.connectivity,
        history_mode=args.history_mode,
        confirmation_frames=args.confirmation_frames,
        roi_insets=args.roi_insets,
    )
    calibration_frames = []
    for _ in range(args.calibration_frames):
        ok, frame = capture.read()
        if not ok:
            break
        frame = cv2.resize(frame, processing_size, interpolation=cv2.INTER_AREA)
        calibration_frames.append(frame)
        detector.feed_calib(frame)
    median_sigma = detector.finish_calib()
    human_final_limiter = None
    if args.final_human_limiter_coco is not None:
        limiter_mask, human_final_limiter = load_final_human_limiter(
            args.final_human_limiter_coco,
            args.source.stem,
            (width, height),
            processing_size,
            category_name=args.final_human_category,
            frame_name=args.final_human_frame_name,
        )
        detector.valid_mask &= limiter_mask

    args.overlay.parent.mkdir(parents=True, exist_ok=True)
    args.chart.parent.mkdir(parents=True, exist_ok=True)
    if args.yolo_export_dir is not None:
        (args.yolo_export_dir / "images").mkdir(parents=True, exist_ok=True)
        (args.yolo_export_dir / "labels").mkdir(parents=True, exist_ok=True)
        dataset_yaml = (
            f"path: {args.yolo_export_dir.resolve()}\n"
            "train: images\n"
            "val: images\n"
            "names:\n"
            "  0: wet\n"
        )
        (args.yolo_export_dir / "data.yaml").write_text(dataset_yaml, encoding="utf-8")
    output_width = args.processing_width * 2
    output_rate = fps * args.output_fps_multiplier / args.write_stride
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
            f"{output_width}x{processing_height}",
            "-r",
            f"{output_rate:.8g}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            str(args.overlay),
        ],
        stdin=subprocess.PIPE,
    )

    print(
        f"fps={fps:.2f} proc={args.processing_width}x{processing_height} "
        f"median_sigma={median_sigma:.5f} thresholds={args.k_weak:.2f}/{args.k_strong:.2f} "
        f"timing={args.timing_profile} delays={near_delay:.2f}/{seed_delay:.2f}s "
        f"connectivity={args.connectivity} min_component={args.min_component_pixels}px "
        f"history={args.history_mode}/{args.confirmation_frames}f "
        f"roi={args.roi_insets}"
    )
    started_at = time.time()
    times = []
    percentages = []
    light_events = []

    def process_frame(frame, frame_index):
        elapsed_s = frame_index / fps
        wet, normalized_difference, light_event = detector.step(frame)
        times.append(elapsed_s)
        percentages.append(float(100 * wet.mean()))
        light_events.append(light_event)
        if args.yolo_export_dir is not None:
            write_yolo_frame(
                args.yolo_export_dir,
                frame_index,
                frame,
                wet | detector.tentative,
            )
        if frame_index % args.write_stride == 0:
            image = render(
                frame,
                wet,
                detector.tentative,
                normalized_difference,
                detector.valid_mask,
                elapsed_s,
                light_event,
                args.combine_history_overlay,
            )
            if encoder.stdin is None:
                raise BrokenPipeError("ffmpeg input pipe is unavailable")
            encoder.stdin.write(image.tobytes())

    frame_index = 0
    try:
        for frame in calibration_frames:
            process_frame(frame, frame_index)
            frame_index += 1

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame = cv2.resize(frame, processing_size, interpolation=cv2.INTER_AREA)
            process_frame(frame, frame_index)
            frame_index += 1
            if frame_index % 1500 == 0:
                print(f"  {frame_index} frames...", flush=True)
    finally:
        capture.release()
        if encoder.stdin is not None:
            encoder.stdin.close()

    return_code = encoder.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, encoder.args)
    if not percentages:
        raise RuntimeError("video contained no readable frames")

    data_path = write_area_outputs(args.chart, times, percentages, light_events)
    if args.settings_output is not None:
        write_run_settings(
            args.settings_output,
            args,
            detector,
            {
                "video_path": str(args.source.resolve()),
                "width": width,
                "height": height,
                "fps": fps,
                "reported_frame_count": source_frame_count,
            },
            {
                "processing_height": processing_height,
                "median_sigma": median_sigma,
                "processed_frames": frame_index,
                "output_fps": output_rate,
                "human_final_limiter": human_final_limiter,
            },
        )
    area_changes = np.diff(percentages)
    print(
        f"elapsed={time.time() - started_at:.0f}s frames={frame_index} "
        f"final_wet%={percentages[-1]:.2f} max_area_step%={area_changes.max(initial=0):.3f}"
    )
    print(f"area_data={data_path}")


if __name__ == "__main__":
    main()

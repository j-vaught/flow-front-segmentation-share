import json

import cv2
import numpy as np
import pytest

from run import (
    load_final_human_limiter,
    mask_to_yolo_lines,
    render_difference_panel,
    resolve_delays,
)
from wetdet import WetDetector, select_components


def textured_frame(height=96, width=128):
    y, x = np.mgrid[:height, :width]
    gray = 85 + 45 * x / (width - 1) + 12 * np.sin(x / 5) + 8 * np.cos(y / 7)
    gray = np.clip(gray, 20, 220).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def calibration_sequence(base, count=8):
    random = np.random.default_rng(4)
    frames = [base]
    for _ in range(count - 1):
        noise = random.integers(-1, 2, base.shape, dtype=np.int16)
        frames.append(np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8))
    return frames


def calibrated_detector(base):
    frames = calibration_sequence(base)
    detector = WetDetector(fps=10, min_speck_px=10)
    for frame in frames:
        detector.feed_calib(frame)
    detector.finish_calib()
    for frame in frames:
        detector.step(frame)
    return detector


def test_timing_profiles_and_manual_overrides():
    assert resolve_delays("zero-frame", None, None) == (0.0, 0.0)
    assert resolve_delays("fast", None, None) == (0.08, 0.35)
    assert resolve_delays("slow", None, None) == (0.18, 0.90)
    assert resolve_delays("slow", 0.12, None) == (0.12, 0.90)
    assert resolve_delays("fast", None, 0.5) == (0.08, 0.5)
    with pytest.raises(ValueError, match="negative"):
        resolve_delays("fast", -0.1, None)


def test_banded_difference_palette_uses_exact_threshold_boundaries():
    normalized_difference = np.array(
        [[0.0, -17.999, -18.0, -19.0, -20.0, -21.0, -22.0, -24.0]],
        dtype=np.float32,
    )
    valid_mask = np.ones(normalized_difference.shape, dtype=bool)
    panel = render_difference_panel(normalized_difference, valid_mask)

    expected_bgr = np.array(
        [
            [77, 65, 31],
            [77, 65, 31],
            [173, 163, 242],
            [64, 46, 204],
            [10, 0, 115],
            [24, 211, 206],
            [20, 149, 135],
            [7, 87, 64],
        ],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(panel[0], expected_bgr)


def test_yolo_segmentation_export_uses_one_normalized_polygon_per_component():
    mask = np.zeros((20, 40), dtype=bool)
    mask[2:8, 4:12] = True
    mask[12:18, 25:36] = True

    lines = mask_to_yolo_lines(mask)

    assert len(lines) == 2
    for line in lines:
        values = line.split()
        assert values[0] == "0"
        coordinates = np.asarray(values[1:], dtype=float)
        assert len(coordinates) >= 6
        assert len(coordinates) % 2 == 0
        assert np.all((coordinates >= 0.0) & (coordinates <= 1.0))


def test_component_size_is_checked_before_closing_can_merge_blobs():
    raw = np.zeros((20, 24), dtype=bool)
    raw[7:10, 6:9] = True
    raw[7:10, 10:13] = True
    kernel = np.ones((5, 5), np.uint8)
    closed_first = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    protected = np.zeros_like(raw)

    assert closed_first.sum() >= 15
    selected = select_components(raw, protected, min_area=15, connectivity=4)
    assert not selected.any()


def test_join_main_keeps_detached_detection_temporary_until_connected():
    detector = WetDetector(fps=30, history_mode="join-main")
    detector.wet = np.zeros((20, 30), dtype=bool)
    detector.tentative = np.zeros((20, 30), dtype=bool)
    detector.tentative_age = np.zeros((20, 30), dtype=np.uint16)

    selected = np.zeros((20, 30), dtype=bool)
    selected[5:15, 3:11] = True
    selected[7:12, 22:27] = True
    detector._update_history(selected)

    assert detector.wet[6:14, 4:10].all()
    assert detector.tentative[8:11, 23:26].all()

    joined = selected.copy()
    joined[9:11, 10:23] = True
    detector._update_history(joined)

    assert detector.wet[8:11, 23:26].all()
    assert not detector.tentative.any()


def test_consecutive_history_promotes_after_requested_frame_count():
    detector = WetDetector(
        fps=30,
        history_mode="consecutive",
        confirmation_frames=3,
    )
    detector.wet = np.zeros((12, 12), dtype=bool)
    detector.tentative = np.zeros((12, 12), dtype=bool)
    detector.tentative_age = np.zeros((12, 12), dtype=np.uint16)
    selected = np.zeros((12, 12), dtype=bool)
    selected[3:8, 4:9] = True

    detector._update_history(selected)
    assert detector.tentative[4:7, 5:8].all()
    assert not detector.wet.any()
    detector._update_history(selected)
    assert not detector.wet.any()
    detector._update_history(selected)
    assert detector.wet[4:7, 5:8].all()
    assert not detector.tentative.any()


def test_delays_cannot_exceed_the_evidence_cap():
    with pytest.raises(ValueError, match="evidence cap"):
        WetDetector(fps=30, t_near=0.5, t_far=3.0, e_cap=2.0)


def test_rolling_reference_half_life_must_be_positive():
    with pytest.raises(ValueError, match="rolling reference half-life"):
        WetDetector(fps=30, rolling_reference_half_life_s=0.0)


def test_zero_frame_delay_accepts_only_current_hysteresis_candidates():
    base = textured_frame()
    frames = calibration_sequence(base)
    detector = WetDetector(
        fps=10,
        t_near=0.0,
        t_far=0.0,
        min_speck_px=10,
    )
    for frame in frames:
        detector.feed_calib(frame)
    detector.finish_calib()
    for frame in frames:
        wet, _, _ = detector.step(frame)
    assert not wet.any()

    wet_frame = base.copy()
    wet_frame[25:75, 70:110] = (wet_frame[25:75, 70:110].astype(np.float32) * 0.55).astype(np.uint8)
    wet, _, _ = detector.step(wet_frame)

    assert wet[30:70, 75:105].mean() > 0.95
    assert wet.mean() < 0.25


def test_rolling_reference_rejects_gradual_drift_but_accepts_abrupt_wetting():
    base = textured_frame()
    frames = calibration_sequence(base)
    detector = WetDetector(
        fps=10,
        t_near=0.0,
        t_far=0.0,
        rolling_reference_half_life_s=1.0,
        min_speck_px=10,
    )
    for frame in frames:
        detector.feed_calib(frame)
    detector.finish_calib()
    for frame in frames:
        detector.step(frame)

    for scale in np.linspace(1.0, 0.75, 80):
        gradual = base.copy()
        gradual[25:75, 70:110] = (gradual[25:75, 70:110].astype(np.float32) * scale).astype(
            np.uint8
        )
        wet, _, _ = detector.step(gradual)

    assert not wet.any()

    abrupt = base.copy()
    abrupt[25:75, 70:110] = (abrupt[25:75, 70:110].astype(np.float32) * 0.45).astype(np.uint8)
    wet, _, _ = detector.step(abrupt)

    assert wet[30:70, 75:105].mean() > 0.95


def test_final_human_limiter_uses_last_matching_wet_annotation(tmp_path):
    coco_path = tmp_path / "human.coco.json"
    coco_path.write_text(
        json.dumps(
            {
                "categories": [{"id": 1, "name": "Wet"}, {"id": 2, "name": "Dry"}],
                "images": [
                    {
                        "id": 1,
                        "width": 40,
                        "height": 20,
                        "file_name": "input_8__frame_000010.png",
                    },
                    {
                        "id": 2,
                        "width": 40,
                        "height": 20,
                        "file_name": "input_8__frame_000020.png",
                    },
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "segmentation": [[0, 0, 10, 0, 10, 10, 0, 10]],
                    },
                    {
                        "id": 2,
                        "image_id": 2,
                        "category_id": 1,
                        "segmentation": [[20, 5, 39, 5, 39, 19, 20, 19]],
                    },
                    {
                        "id": 3,
                        "image_id": 2,
                        "category_id": 2,
                        "segmentation": [[24, 8, 30, 8, 30, 14, 24, 14]],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    limiter, metadata = load_final_human_limiter(
        coco_path,
        "input_8",
        (40, 20),
        (20, 10),
    )

    assert metadata["image_name"] == "input_8__frame_000020.png"
    assert metadata["annotation_count"] == 1
    assert metadata["excluded_annotation_count"] == 1
    assert limiter[3, 11:19].all()
    assert not limiter[5:7, 13:15].any()
    assert not limiter[:3, :5].any()


def test_first_frame_is_exact_reference():
    base = textured_frame()
    frames = calibration_sequence(base)
    detector = WetDetector(fps=10)
    for frame in frames:
        detector.feed_calib(frame)
    detector.finish_calib()

    first_luminance = cv2.cvtColor(frames[0], cv2.COLOR_BGR2Lab)[:, :, 0].astype(np.float32)
    expected = cv2.GaussianBlur(first_luminance, (0, 0), detector.smooth_sigma)

    np.testing.assert_allclose(np.exp(detector.logref) - 1.0, expected, atol=5e-5)


def test_whole_image_lighting_shift_does_not_create_wet_area():
    base = textured_frame()
    detector = calibrated_detector(base)
    width = base.shape[1]
    gradient = np.linspace(-5, 10, width)[None, :, None]
    brighter = np.clip(base.astype(np.float32) * 1.3 + gradient, 0, 255).astype(np.uint8)

    _, _, light_event = detector.step(brighter)
    assert light_event
    for _ in range(19):
        wet, _, _ = detector.step(brighter)

    assert not wet.any()


def test_local_detection_remains_visible_during_whole_image_lighting_change():
    base = textured_frame()
    frames = calibration_sequence(base)
    detector = WetDetector(
        fps=10,
        t_near=0.0,
        t_far=0.0,
        min_speck_px=10,
        history_mode="consecutive",
        confirmation_frames=50,
    )
    for frame in frames:
        detector.feed_calib(frame)
    detector.finish_calib()
    for frame in frames:
        detector.step(frame)

    brighter = np.clip(base.astype(np.float32) * 1.3, 0, 255).astype(np.uint8)
    brighter[25:75, 70:110] = (brighter[25:75, 70:110].astype(np.float32) * 0.45).astype(np.uint8)

    wet, normalized_difference, light_event = detector.step(brighter)

    assert light_event
    assert not wet.any()
    assert normalized_difference[30:70, 75:105].mean() < -21.0
    assert detector.tentative[30:70, 75:105].mean() > 0.95


def test_local_darkening_is_detected_and_remains_irreversible():
    base = textured_frame()
    detector = calibrated_detector(base)
    wet_frame = base.copy()
    wet_frame[25:75, 70:110] = (wet_frame[25:75, 70:110].astype(np.float32) * 0.55).astype(np.uint8)

    detected_on_frame = None
    for frame_number in range(1, 16):
        wet, _, light_event = detector.step(wet_frame)
        if detected_on_frame is None and wet[30:70, 75:105].mean() > 0.95:
            detected_on_frame = frame_number

    assert not light_event
    assert detected_on_frame is not None
    assert detected_on_frame <= 4
    assert wet[30:70, 75:105].mean() > 0.95
    detected = wet.copy()

    for _ in range(20):
        wet, _, _ = detector.step(base)

    assert np.array_equal(wet, detected)


def test_roi_insets_prevent_edge_artifacts_from_becoming_wet():
    base = textured_frame()
    frames = calibration_sequence(base)
    detector = WetDetector(
        fps=10,
        min_speck_px=10,
        roi_insets=(14, 12, 16, 13),
    )
    for frame in frames:
        detector.feed_calib(frame)
    detector.finish_calib()
    for frame in frames:
        detector.step(frame)

    edge_change = base.copy()
    edge_change[:6] //= 2
    edge_change[-7:] //= 2
    edge_change[:, :8] //= 2
    edge_change[:, -10:] //= 2
    for _ in range(15):
        wet, _, _ = detector.step(edge_change)

    assert not wet.any()

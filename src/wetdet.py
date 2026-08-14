"""Wet-area detection pipeline.

Stages.

1. Use the first video frame as the dry reference.
2. Estimate frame-to-frame lighting changes from the entire image.
3. Remove the robust global and low-frequency illumination change.
4. Normalize by per-pixel noise measured from temporal differences.
5. Apply hysteresis, temporal persistence, and growth connectivity.
6. Exclude saturated pixels and remove small components.
7. Keep the wetted mask irreversible, as expected for resin infusion.
"""

import cv2
import numpy as np


def hysteresis(strong, weak, connectivity=4):
    """Keep weak-mask components that contain at least one strong pixel."""
    n, lab = cv2.connectedComponents(weak.astype(np.uint8), connectivity=connectivity)
    if n <= 1:
        return np.zeros_like(strong, bool)
    keep = np.zeros(n, bool)
    keep_ids = np.unique(lab[strong])
    keep[keep_ids] = True
    keep[0] = False
    return keep[lab]


def select_components(mask, protected, min_area, connectivity=4):
    """Keep sufficiently large components and components touching protected pixels."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=connectivity,
    )
    keep = np.zeros(n, bool)
    for label in range(1, n):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            keep[label] = True
    touching = np.unique(labels[protected])
    keep[touching[touching > 0]] = True
    return keep[np.asarray(labels, dtype=np.intp)] | protected


class WetDetector:
    def __init__(
        self,
        fps,
        k_strong=21.0,
        k_weak=18.0,
        t_near=0.08,
        t_far=0.35,
        e_cap=2.0,
        decay=0.7,
        sigma_floor=0.004,
        smooth_sigma=2.0,
        rolling_reference_half_life_s=None,
        min_speck_px=25,
        near_radius=9,
        light_event_frac=0.60,
        light_change_floor=0.01,
        light_inlier_sigma=3.5,
        light_inlier_floor=0.008,
        light_settle_time=0.5,
        connectivity=4,
        history_mode="immediate",
        confirmation_frames=20,
        roi_insets=(0, 0, 0, 0),
    ):
        if fps <= 0:
            raise ValueError("fps must be positive")
        if e_cap <= 0:
            raise ValueError("evidence cap must be positive")
        if not 0 <= t_near <= t_far <= e_cap:
            raise ValueError("delays must satisfy 0 <= near delay <= seed delay <= evidence cap")
        self.fps = fps
        self.dt = 1.0 / fps
        self.kS, self.kW = k_strong, k_weak
        self.t_near, self.t_far = t_near, t_far
        self.e_cap, self.decay = e_cap, decay
        self.sigma_floor = sigma_floor
        self.smooth_sigma = smooth_sigma
        if rolling_reference_half_life_s is not None and rolling_reference_half_life_s <= 0:
            raise ValueError("rolling reference half-life must be positive")
        self.rolling_reference_half_life_s = rolling_reference_half_life_s
        self.rolling_reference_alpha = (
            1.0 - np.exp(-np.log(2.0) * self.dt / rolling_reference_half_life_s)
            if rolling_reference_half_life_s is not None
            else None
        )
        self.min_speck = min_speck_px
        self.near_r = near_radius
        self.light_event_frac = light_event_frac
        self.light_change_floor = light_change_floor
        self.light_inlier_sigma = light_inlier_sigma
        self.light_inlier_floor = light_inlier_floor
        self.light_settle_time = light_settle_time
        if connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")
        self.connectivity = connectivity
        if history_mode not in {"immediate", "join-main", "consecutive"}:
            raise ValueError("history mode must be immediate, join-main, or consecutive")
        if confirmation_frames <= 0:
            raise ValueError("confirmation frames must be positive")
        self.history_mode = history_mode
        self.confirmation_frames = confirmation_frames
        self.roi_insets = tuple(int(value) for value in roi_insets)
        if len(self.roi_insets) != 4 or any(value < 0 for value in self.roi_insets):
            raise ValueError("roi_insets must contain four nonnegative values")
        self.calib_stack = []
        self.ready = False

    def _lum(self, bgr):
        """Smoothed L channel (CIE Lab) as float."""
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
        L = lab[:, :, 0].astype(np.float32)
        self._raw_L = L
        return cv2.GaussianBlur(L, (0, 0), self.smooth_sigma)

    @staticmethod
    def _masked_surface(values, mask):
        """Estimate a smooth field using masked normalized convolution."""
        mask_float = mask.astype(np.float32)
        h, w = values.shape
        sh, sw = max(h // 8, 8), max(w // 8, 8)
        values_small = cv2.resize(
            values * mask_float,
            (sw, sh),
            interpolation=cv2.INTER_AREA,
        )
        weights_small = cv2.resize(mask_float, (sw, sh), interpolation=cv2.INTER_AREA)
        sig = max(min(sh, sw) / 5.0, 2.0)
        numerator = cv2.GaussianBlur(values_small, (0, 0), sig)
        denominator = cv2.GaussianBlur(weights_small, (0, 0), sig)
        surface_small = numerator / np.maximum(denominator, 1e-3)
        return cv2.resize(surface_small, (w, h), interpolation=cv2.INTER_LINEAR)

    def _illumination_step(self, log_luminance):
        """Track lighting from robust, whole-image frame differences.

        A wet front changes a local subset of pixels between adjacent frames. A lamp
        or exposure change affects most of the image. The spatial median therefore
        identifies the global component, and a robust inlier mask prevents the local
        front from contaminating the low-frequency illumination surface.
        """
        delta = log_luminance - self.prev_log_luminance
        valid = (self._raw_L > 3) & (self._raw_L < 250) & (self.prev_raw_L > 3)
        valid &= self.prev_raw_L < 250

        if valid.mean() < 0.25:
            self.prev_log_luminance = log_luminance
            self.prev_raw_L = self._raw_L.copy()
            return False

        center = float(np.median(delta[valid]))
        residual = delta - center
        mad = float(1.4826 * np.median(np.abs(residual[valid])))
        tolerance = max(self.light_inlier_sigma * mad, self.light_inlier_floor)
        stable = valid & (np.abs(residual) <= tolerance)

        illumination_delta = self._masked_surface(delta, stable)
        self.illumination += illumination_delta

        positive_fraction = float(np.mean(delta[valid] >= self.light_change_floor))
        negative_fraction = float(np.mean(delta[valid] <= -self.light_change_floor))
        light_event = max(positive_fraction, negative_fraction) >= self.light_event_frac

        self.prev_log_luminance = log_luminance
        self.prev_raw_L = self._raw_L.copy()
        return light_event

    def feed_calib(self, bgr):
        luminance = self._lum(bgr)
        if not self.calib_stack:
            self.ref_raw = self._raw_L.copy()
        self.calib_stack.append(luminance)

    def finish_calib(self):
        if not self.calib_stack:
            raise ValueError("calibration requires at least one frame")

        stack = np.stack(self.calib_stack)
        ref = stack[0].copy()
        self.logref = np.log(ref + 1.0)

        log_stack = np.log(stack + 1.0)
        if len(stack) > 1:
            differences = np.diff(log_stack, axis=0)
            differences -= np.median(differences, axis=(1, 2), keepdims=True)
            difference_center = np.median(differences, axis=0)
            difference_mad = np.median(
                np.abs(differences - difference_center),
                axis=0,
            )
            sigma = 1.4826 * difference_mad / np.sqrt(2.0)
        else:
            sigma = np.zeros_like(ref)
        self.sigma = np.maximum(sigma, self.sigma_floor).astype(np.float32)

        h, w = ref.shape
        left, top, right, bottom = self.roi_insets
        if left + right >= w or top + bottom >= h:
            raise ValueError("roi_insets leave no valid image area")
        self.valid_mask = np.zeros((h, w), bool)
        self.valid_mask[top : h - bottom, left : w - right] = True
        self.E = np.zeros((h, w), np.float32)
        self.wet = np.zeros((h, w), bool)
        self.tentative = np.zeros((h, w), bool)
        self.tentative_age = np.zeros((h, w), np.uint16)
        self.illumination = np.zeros((h, w), np.float32)
        self.rolling_logref = (
            self.logref.copy() if self.rolling_reference_half_life_s is not None else None
        )
        self.prev_log_luminance = self.logref.copy()
        self.prev_raw_L = self.ref_raw.copy()
        self.light_hold_frames = 0
        self.ready = True
        self.calib_stack.clear()
        return float(np.median(self.sigma))

    def _largest_component(self, mask):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8),
            connectivity=self.connectivity,
        )
        if count <= 1:
            return np.zeros_like(mask)
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return labels == largest

    def _update_history(self, selected):
        if self.history_mode == "immediate":
            self.wet |= selected
            self.tentative.fill(False)
            self.tentative_age.fill(0)
            return

        if self.history_mode == "join-main":
            if not self.wet.any():
                self.wet |= self._largest_component(selected)
            else:
                _, labels = cv2.connectedComponents(
                    selected.astype(np.uint8),
                    connectivity=self.connectivity,
                )
                joined_labels = np.unique(labels[self.wet])
                joined_labels = joined_labels[joined_labels > 0]
                if joined_labels.size:
                    self.wet |= np.isin(labels, joined_labels)
            self.tentative = selected & ~self.wet
            self.tentative_age.fill(0)
            return

        current_tentative = selected & ~self.wet
        self.tentative_age = np.where(
            current_tentative,
            np.minimum(self.tentative_age.astype(np.uint32) + 1, np.iinfo(np.uint16).max),
            0,
        ).astype(np.uint16)
        promoted = self.tentative_age >= self.confirmation_frames
        self.wet |= promoted
        self.tentative = current_tentative & ~promoted

    def step(self, bgr):
        if not self.ready:
            raise RuntimeError("finish_calib must be called before step")

        L = self._lum(bgr)
        log_luminance = np.log(L + 1.0)
        light_event = self._illumination_step(log_luminance)
        corrected_log_luminance = log_luminance - self.illumination
        fixed_difference = corrected_log_luminance - self.logref
        fixed_normalized_difference = fixed_difference / self.sigma
        if self.rolling_logref is None:
            Dn = fixed_normalized_difference
        else:
            rolling_difference = corrected_log_luminance - self.rolling_logref
            rolling_normalized_difference = rolling_difference / self.sigma
            Dn = np.maximum(fixed_normalized_difference, rolling_normalized_difference)

        sat = (self._raw_L >= 250) | (self.ref_raw >= 250) | (self._raw_L <= 3)
        sat |= ~self.valid_mask

        strong = (Dn <= -self.kS) & ~sat
        weak = (Dn <= -self.kW) & ~sat
        hyst = hysteresis(strong, weak, connectivity=self.connectivity)

        if light_event:
            self.light_hold_frames = max(
                self.light_hold_frames,
                int(np.ceil(self.light_settle_time * self.fps)),
            )
            self.E[~self.wet] = 0.0

        suppress_evidence = self.light_hold_frames > 0
        if suppress_evidence:
            self.light_hold_frames -= 1
        else:
            self.E = np.clip(
                self.E + np.where(hyst, self.dt, -self.decay * self.dt),
                0.0,
                self.e_cap,
            )

        near = cv2.dilate(
            self.wet.astype(np.uint8),
            np.ones((2 * self.near_r + 1, 2 * self.near_r + 1), np.uint8),
        ).astype(bool)
        novel_valid = self.valid_mask & ~self.wet
        novel_fraction = float(np.mean(hyst[novel_valid])) if novel_valid.any() else 0.0
        corrected_detection_is_local = novel_fraction < self.light_event_frac
        immediate = (
            hyst if not suppress_evidence or corrected_detection_is_local else np.zeros_like(hyst)
        )
        near_ready = immediate if self.t_near == 0 else self.t_near <= self.E
        seed_ready = immediate if self.t_far == 0 else self.t_far <= self.E
        wet_new = (near_ready & near) | seed_ready
        wet_new |= self.wet

        selected = select_components(
            wet_new,
            self.wet,
            self.min_speck,
            connectivity=self.connectivity,
        )
        closed = cv2.morphologyEx(
            selected.astype(np.uint8),
            cv2.MORPH_CLOSE,
            np.ones((5, 5), np.uint8),
        ).astype(bool)
        selected = (closed | self.wet) & self.valid_mask
        self._update_history(selected)
        self.wet &= self.valid_mask
        self.tentative &= self.valid_mask

        if self.rolling_logref is not None and not light_event:
            update_reference = self.valid_mask & ~sat & ~weak & ~self.wet & ~self.tentative
            self.rolling_logref[update_reference] += self.rolling_reference_alpha * (
                corrected_log_luminance[update_reference] - self.rolling_logref[update_reference]
            )

        return self.wet, Dn, light_event

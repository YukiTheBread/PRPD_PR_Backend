"""
Image processing utilities ported from PRPD_4_Gap_Time Colab code.
All pixel-level work: detect plot frame, phase conversion, gap-line detection.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


# ── plot frame detection ───────────────────────────────────────────────────────

def detect_prpd_plot_frame(img_bgr: np.ndarray):
    """
    Auto-detect the rectangular PRPD plot area using contour detection.
    Falls back to projection-based method, then to fixed defaults.

    Returns:
        x_left, x_right, y_top, y_bottom (int), status (str), candidates (list)
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 50, 150)
    kernel = np.ones((3, 3), np.uint8)
    edges_dilated = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(
        edges_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    img_h, img_w = gray.shape
    img_area = img_w * img_h
    candidates = []

    for cnt in contours:
        x, y, ww, hh = cv2.boundingRect(cnt)
        area = ww * hh
        if area < 0.08 * img_area:
            continue
        if area > 0.90 * img_area:
            continue
        if ww < 0.35 * img_w:
            continue
        if hh < 0.25 * img_h:
            continue
        aspect = ww / max(hh, 1)
        if aspect < 0.8 or aspect > 2.5:
            continue
        cx = x + ww / 2
        cy = y + hh / 2
        center_score = 1.0 - (
            abs(cx - img_w / 2) / (img_w / 2) * 0.5
            + abs(cy - img_h / 2) / (img_h / 2) * 0.5
        )
        score = area * center_score
        candidates.append({"x": x, "y": y, "w": ww, "h": hh, "score": score})

    if candidates:
        best = sorted(candidates, key=lambda d: d["score"], reverse=True)[0]
        return (
            best["x"], best["x"] + best["w"],
            best["y"], best["y"] + best["h"],
            "contour_detected", candidates,
        )

    # ── fallback: projection ──────────────────────────────────────────────────
    dark = gray < 120
    col_sum = dark.sum(axis=0)
    row_sum = dark.sum(axis=1)
    col_thr = max(20, int(0.18 * img_h))
    row_thr = max(20, int(0.18 * img_w))
    xs = np.where(col_sum > col_thr)[0]
    ys = np.where(row_sum > row_thr)[0]

    if len(xs) > 5 and len(ys) > 5:
        xl, xr = int(xs.min()), int(xs.max())
        yt, yb = int(ys.min()), int(ys.max())
        if (xr - xl) > 0.90 * img_w:
            xl, xr = int(img_w * 0.18), int(img_w * 0.88)
        if (yb - yt) > 0.90 * img_h:
            yt, yb = int(img_h * 0.15), int(img_h * 0.85)
        return xl, xr, yt, yb, "projection_fallback", candidates

    # ── final fallback: fixed defaults ────────────────────────────────────────
    return (
        int(img_w * 0.18), int(img_w * 0.88),
        int(img_h * 0.15), int(img_h * 0.85),
        "manual_required", candidates,
    )


# ── phase / pixel conversion ──────────────────────────────────────────────────

def pixel_to_phase_deg(x_pixel: float, x_left: int, x_right: int) -> float:
    return (x_pixel - x_left) / (x_right - x_left) * 360.0


def phase_deg_to_pixel(phase_deg: float, x_left: int, x_right: int) -> float:
    return x_left + (phase_deg / 360.0) * (x_right - x_left)


# ── gap-line detection (rule-based) ──────────────────────────────────────────

def detect_gap_lines_rule_based(
    img_bgr: np.ndarray,
    x_left: int, x_right: int,
    y_top: int, y_bottom: int,
) -> Tuple[Optional[dict], str]:
    """
    Detect positive and negative discharge clusters and find gap lines.
    Mirrors the rule-based logic from PRPD_4_Gap_Time Part 5–8.

    Returns (result_dict | None, status_str)
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    roi = gray[y_top:y_bottom, x_left:x_right]
    roi_h, roi_w = roi.shape
    y_mid_roi = roi_h // 2

    # find "active" columns (dark pixels — discharge dots)
    dark_mask = roi < 180
    col_sum = dark_mask.sum(axis=0)
    threshold = max(2, int(roi_h * 0.05))
    active_cols = np.where(col_sum > threshold)[0]

    if len(active_cols) < 5:
        return None, "no_clear_discharge_cluster_detected"

    # split into positive (upper half) and negative (lower half)
    pos_mask = dark_mask[:y_mid_roi, :]
    neg_mask = dark_mask[y_mid_roi:, :]
    pos_col_sum = pos_mask.sum(axis=0)
    neg_col_sum = neg_mask.sum(axis=0)

    pos_threshold = max(1, int(y_mid_roi * 0.04))
    neg_threshold = max(1, int((roi_h - y_mid_roi) * 0.04))

    pos_active = np.where(pos_col_sum > pos_threshold)[0]
    neg_active = np.where(neg_col_sum > neg_threshold)[0]

    has_positive = len(pos_active) > 3
    has_negative = len(neg_active) > 3

    if not has_positive and not has_negative:
        return None, "no_clear_discharge_cluster_detected"
    if has_positive and not has_negative:
        return None, "single_discharge_cluster_detected_positive_only"
    if has_negative and not has_positive:
        return None, "single_discharge_cluster_detected_negative_only"

    # cluster bounding boxes (in ROI coordinates)
    pos_left_roi  = int(pos_active.min())
    pos_right_roi = int(pos_active.max())
    neg_left_roi  = int(neg_active.min())
    neg_right_roi = int(neg_active.max())

    # check overlap
    overlap = not (pos_right_roi < neg_left_roi or neg_right_roi < pos_left_roi)
    if overlap:
        return None, "clusters_overlap_or_unclear"

    # gap region — between the two clusters
    gap_left_roi  = min(pos_right_roi, neg_right_roi)
    gap_right_roi = max(pos_left_roi, neg_left_roi)

    if gap_right_roi <= gap_left_roi:
        return None, "gap_too_small_or_invalid"

    # convert ROI pixel → full-image pixel
    left_line_x  = x_left + gap_left_roi
    right_line_x = x_left + gap_right_roi

    # convert → phase degrees
    left_phase  = pixel_to_phase_deg(left_line_x,  x_left, x_right)
    right_phase = pixel_to_phase_deg(right_line_x, x_left, x_right)

    result = {
        "left_line_x":  left_line_x,
        "right_line_x": right_line_x,
        "left_phase_deg":  round(left_phase,  4),
        "right_phase_deg": round(right_phase, 4),
        "positive_x_range_pixel": [x_left + pos_left_roi, x_left + pos_right_roi],
        "negative_x_range_pixel": [x_left + neg_left_roi, x_left + neg_right_roi],
        "positive_x_range_phase": [
            round(pixel_to_phase_deg(x_left + pos_left_roi,  x_left, x_right), 2),
            round(pixel_to_phase_deg(x_left + pos_right_roi, x_left, x_right), 2),
        ],
        "negative_x_range_phase": [
            round(pixel_to_phase_deg(x_left + neg_left_roi,  x_left, x_right), 2),
            round(pixel_to_phase_deg(x_left + neg_right_roi, x_left, x_right), 2),
        ],
        "detected_case": "two_cluster_gap_detected",
    }
    return result, "ok"


# ── internal sanity check ─────────────────────────────────────────────────────

def run_internal_sanity_check(
    img_bgr: np.ndarray,
    x_left: int, x_right: int,
    y_top: int, y_bottom: int,
) -> dict:
    """
    Check quadrant pixel mass ratios (≥0.15 each) — from PRPD_2_Only Part 6.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    roi = gray[y_top:y_bottom, x_left:x_right]
    roi_h, roi_w = roi.shape
    y_mid = roi_h // 2
    x_mid = roi_w // 2

    dark = roi < 180
    total = int(dark.sum())
    if total == 0:
        return {"internal_ok": False, "ratios": {}, "note": "no dark pixels in ROI"}

    upper = int(dark[:y_mid, :].sum())
    lower = int(dark[y_mid:, :].sum())
    left  = int(dark[:, :x_mid].sum())
    right = int(dark[:, x_mid:].sum())

    ratios = {
        "upper": round(upper / total, 3),
        "lower": round(lower / total, 3),
        "left":  round(left  / total, 3),
        "right": round(right / total, 3),
    }
    ul_ok = ratios["upper"] >= 0.15 and ratios["lower"] >= 0.15
    lr_ok = ratios["left"]  >= 0.15 and ratios["right"] >= 0.15
    return {
        "internal_ok":     ul_ok and lr_ok,
        "upper_lower_ok":  ul_ok,
        "left_right_ok":   lr_ok,
        "ratios":          ratios,
    }

"""
Visualization helpers — draw calibration frame, gap lines, and cluster highlights.
Returns base64-encoded PNG strings (no file I/O needed for API responses).
"""

import io
import base64
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Optional


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def draw_calibration_overlay(
    img_rgb: np.ndarray,
    x_left: int, x_right: int,
    y_top: int, y_bottom: int,
    detection_status: str = "",
    record_id: str = "",
) -> str:
    """
    Draw orange frame + blue 0°/360° lines + gray 90/180/270° guides.
    Returns base64 PNG.
    """
    h, w = img_rgb.shape[:2]

    def phase_to_x(deg):
        return x_left + (deg / 360.0) * (x_right - x_left)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.imshow(img_rgb)

    # orange plot frame
    rect = patches.Rectangle(
        (x_left, y_top),
        x_right - x_left,
        y_bottom - y_top,
        linewidth=2.5, edgecolor="orange", facecolor="none",
        label="Detected plot frame",
    )
    ax.add_patch(rect)

    # blue 0° and 360° lines
    ax.axvline(x_left,  color="blue", linestyle="--", linewidth=2.0, label="0°")
    ax.axvline(x_right, color="blue", linestyle="--", linewidth=2.0, label="360°")

    # gray reference lines
    for deg in [90, 180, 270]:
        ax.axvline(
            phase_to_x(deg),
            color="gray", linestyle=":", linewidth=1.2,
            label="90/180/270°" if deg == 90 else None,
        )

    ax.set_title(
        f"{record_id}  |  Calibration  |  status: {detection_status}\n"
        f"x_left={x_left}  x_right={x_right}  y_top={y_top}  y_bottom={y_bottom}  "
        f"[{x_right-x_left}×{y_bottom-y_top} px]",
        fontsize=9,
    )
    ax.axis("off")
    ax.legend(loc="upper right", fontsize=8)
    return _fig_to_b64(fig)


def draw_gap_time_overlay(
    img_rgb: np.ndarray,
    x_left: int, x_right: int,
    y_top: int, y_bottom: int,
    left_line_x: int, right_line_x: int,
    gap_time_ms: Optional[float],
    gap_angle_deg: float,
    severity: str,
    pd_source_type: str,
    auto_gap_result: Optional[dict] = None,
    record_id: str = "",
) -> str:
    """
    Draw calibration frame + cluster highlights (yellow/cyan) + red/green gap lines.
    Returns base64 PNG.
    """
    def phase_to_x(deg):
        return x_left + (deg / 360.0) * (x_right - x_left)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.imshow(img_rgb)

    # orange frame
    rect = patches.Rectangle(
        (x_left, y_top), x_right - x_left, y_bottom - y_top,
        linewidth=2.0, edgecolor="orange", facecolor="none",
        label="Plot frame",
    )
    ax.add_patch(rect)

    # blue axis lines
    ax.axvline(x_left,  color="blue", linestyle="--", linewidth=1.5, label="0°")
    ax.axvline(x_right, color="blue", linestyle="--", linewidth=1.5, label="360°")

    # cluster highlights
    if auto_gap_result:
        pos_range = auto_gap_result.get("positive_x_range_pixel")
        neg_range = auto_gap_result.get("negative_x_range_pixel")
        if pos_range:
            ax.axvspan(pos_range[0], pos_range[1], color="yellow", alpha=0.18,
                       label="Positive cluster")
        if neg_range:
            ax.axvspan(neg_range[0], neg_range[1], color="cyan",   alpha=0.18,
                       label="Negative cluster")

    # gap lines
    ax.axvline(left_line_x,  color="red",   linewidth=2.5, label="Left gap line")
    ax.axvline(right_line_x, color="#22cc44", linewidth=2.5, label="Right gap line")

    # gap shading
    ax.axvspan(left_line_x, right_line_x, color="gold", alpha=0.10)

    gap_str = f"{gap_time_ms:.2f} ms" if gap_time_ms is not None else "Not measurable"
    ax.set_title(
        f"{record_id}  |  PD source: {pd_source_type}\n"
        f"Gap angle = {gap_angle_deg:.2f}°  |  Gap time = {gap_str}  |  Severity = {severity}",
        fontsize=9,
    )
    ax.axis("off")
    ax.legend(loc="upper right", fontsize=8)
    return _fig_to_b64(fig)


def draw_prediction_overlay(
    img_rgb: np.ndarray,
    x_left: int, x_right: int,
    y_top: int, y_bottom: int,
    final_result: str,
    scores: dict,
    record_id: str = "",
) -> str:
    """
    Draw calibration frame and show classification result as overlay text.
    Returns base64 PNG.
    """
    COLORS = {"Corona": "#E07B39", "Surface": "#3E8E7E",
               "Internal": "#6457A6", "Non-identified": "#888888",
               "Mixed PD Suspected": "#C0392B"}
    color = COLORS.get(final_result, "#333333")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.imshow(img_rgb)

    rect = patches.Rectangle(
        (x_left, y_top), x_right - x_left, y_bottom - y_top,
        linewidth=2.5, edgecolor="orange", facecolor="none",
    )
    ax.add_patch(rect)

    # result label inside frame
    ax.text(
        (x_left + x_right) / 2, y_top + 18,
        final_result,
        color=color, fontsize=15, fontweight="bold",
        ha="center", va="center",
        bbox=dict(facecolor="white", alpha=0.75, edgecolor=color, linewidth=1.5, boxstyle="round,pad=0.3"),
    )

    score_str = "  |  ".join(
        f"{k.capitalize()}: {v:.1f}%" for k, v in scores.items()
    )
    ax.set_title(
        f"{record_id}  |  AI result: {final_result}\n{score_str}",
        fontsize=9,
    )
    ax.axis("off")
    return _fig_to_b64(fig)

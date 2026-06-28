"""
Decision logic ported from PRPD_2_Only, PRPD_3_Hybrid, PRPD_4_Gap_Time Colab code.
Pure Python — no ML imports needed here.
"""

from typing import Optional

# ── constants ─────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 85.0   # %
TOPCLASS_THRESHOLD   = 30.0   # %
INTERNAL_HIGH_CONF   = 95.0   # %
CYCLE_TIME_MS        = 20.0   # 50 Hz


def _cap(s: str) -> str:
    return s.capitalize()


# ── PD classification ─────────────────────────────────────────────────────────

def classify_prpd_only(scores: dict, sanity: dict) -> dict:
    """
    Strict mode (Model 2 — PRPD only, sigmoid).
    scores = {"corona": float, "surface": float, "internal": float}  in %
    """
    top_class = max(scores, key=scores.get)
    top_score = scores[top_class]

    if top_score >= CONFIDENCE_THRESHOLD:
        if top_class == "internal" and top_score < INTERNAL_HIGH_CONF:
            if not sanity.get("internal_ok", True):
                return {
                    "final_result": "Non-identified",
                    "status": "overridden_by_sanity_check",
                    "decision_rule": (
                        f"Internal {top_score:.1f}% ≥ 85% แต่ไม่ผ่าน quadrant sanity check "
                        f"(ratio < 0.15) → override เป็น Non-identified"
                    ),
                    "non_identified_percent": round(100 - top_score, 1),
                    "rule_rejected": True,
                    "needs_sanity_check": True,
                }
            return {
                "final_result": "Internal",
                "status": "identified",
                "decision_rule": (
                    f"Internal {top_score:.1f}% ≥ 85% และผ่าน sanity check ทุก quadrant"
                ),
                "non_identified_percent": 0.0,
                "rule_rejected": False,
                "needs_sanity_check": True,
            }
        return {
            "final_result": _cap(top_class),
            "status": "identified",
            "decision_rule": f"{_cap(top_class)} {top_score:.1f}% ≥ CONFIDENCE_THRESHOLD (85%)",
            "non_identified_percent": 0.0,
            "rule_rejected": False,
            "needs_sanity_check": False,
        }

    return {
        "final_result": "Non-identified",
        "status": "below_threshold",
        "decision_rule": f"max confidence {top_score:.1f}% < 85% → Non-identified",
        "non_identified_percent": round(100 - top_score, 1),
        "rule_rejected": False,
        "needs_sanity_check": False,
    }


def classify_hybrid(scores: dict) -> dict:
    """
    Loose mode (Model 3 — PRPD + TF hybrid, sigmoid).
    Uses TOPCLASS_THRESHOLD (30%) — from PRPD_3_Hybrid Part 10.
    """
    top_class = max(scores, key=scores.get)
    top_score = scores[top_class]

    if top_score <= TOPCLASS_THRESHOLD:
        return {
            "final_result": "Non-identified",
            "status": "below_threshold_loose",
            "decision_rule": f"ทุก class ≤ 30% (top={top_score:.1f}%) → Non-identified",
            "non_identified_percent": round(100 - top_score, 1),
            "rule_rejected": False,
            "needs_sanity_check": False,
        }

    # check for multi-class high scores (Hybrid SMART FINAL RESULT)
    over_threshold = {k: v for k, v in scores.items() if v > TOPCLASS_THRESHOLD}
    if len(over_threshold) > 1:
        top2 = sorted(over_threshold.items(), key=lambda x: -x[1])[:2]
        return {
            "final_result": "Mixed PD Suspected",
            "status": "hybrid_mixed",
            "decision_rule": (
                f"หลาย class เกิน 30%: "
                + ", ".join(f"{_cap(k)} {v:.1f}%" for k, v in top2)
            ),
            "non_identified_percent": None,
            "rule_rejected": False,
            "needs_sanity_check": False,
        }

    return {
        "final_result": _cap(top_class),
        "status": "identified_loose",
        "decision_rule": (
            f"{_cap(top_class)} {top_score:.1f}% > TOPCLASS_THRESHOLD (30%) "
            f"— Hybrid mode ไม่บังคับเกณฑ์ 85%"
        ),
        "non_identified_percent": 0.0,
        "rule_rejected": False,
        "needs_sanity_check": False,
    }


# ── PD source selection (5-rule cascade from PRPD_4) ─────────────────────────

def select_pd_source(scores: dict) -> dict:
    corona   = scores.get("corona", 0)
    surface  = scores.get("surface", 0)
    internal = scores.get("internal", 0)

    if surface > 60 and internal > 60:
        return {
            "pd_rule_class": "Joint",
            "pd_source_type": "Terminations / Joint",
            "is_strong_rule": True,
            "rule_no": 1,
            "rule_text": "Surface > 60% และ Internal > 60%",
        }
    if corona > 80:
        return {
            "pd_rule_class": "Corona",
            "pd_source_type": "Floating / Corona / Bad contact",
            "is_strong_rule": True,
            "rule_no": 2,
            "rule_text": "Corona > 80%",
        }
    if surface > 80:
        return {
            "pd_rule_class": "Surface",
            "pd_source_type": "Outside surface discharge",
            "is_strong_rule": True,
            "rule_no": 3,
            "rule_text": "Surface > 80%",
        }
    if internal > 80:
        return {
            "pd_rule_class": "Internal",
            "pd_source_type": "Internal",
            "is_strong_rule": True,
            "rule_no": 4,
            "rule_text": "Internal > 80%",
        }
    top_class = max(scores, key=scores.get)
    return {
        "pd_rule_class": _cap(top_class),
        "pd_source_type": _class_to_pd_source(top_class),
        "is_strong_rule": False,
        "rule_no": 5,
        "rule_text": f"ไม่ตรงข้อใดข้างต้น → top_class = {_cap(top_class)} ({scores[top_class]:.1f}%)",
    }


def _class_to_pd_source(cls: str) -> str:
    return {
        "corona":   "Floating / Corona / Bad contact",
        "surface":  "Outside surface discharge",
        "internal": "Internal",
    }.get(cls, "Unknown")


# ── gap time calculation (PRPD_4 Part 9) ────────────────────────────────────

def gap_angle_to_ms(gap_angle_deg: float) -> float:
    return abs(gap_angle_deg) * CYCLE_TIME_MS / 360.0


def gap_time_band(gap_time_ms: float) -> str:
    if gap_time_ms > 7:
        return "มากกว่า 7 ms"
    if gap_time_ms >= 4:
        return "4 ถึง 7 ms"
    return "น้อยกว่า 4 ms"


def severity_from_gap_and_source(pd_source_type: str, gap_time_ms: Optional[float]) -> str:
    if gap_time_ms is None:
        return "Not measurable"
    group1 = {"Floating / Corona / Bad contact", "Outside surface discharge"}
    group2 = {"Terminations / Joint", "Internal"}
    if pd_source_type in group1:
        if gap_time_ms > 7:   return "Initial"
        if gap_time_ms >= 4:  return "Moderate"
        return "High"
    if pd_source_type in group2:
        if gap_time_ms > 7:   return "Moderate"
        return "High"
    return "Unknown"


def compute_gap_time_result(
    left_line_pixel: int,
    right_line_pixel: int,
    x_left: int,
    x_right: int,
    pd_source_type: str,
    auto_gap_result: Optional[dict] = None,
) -> dict:
    """
    Given final gap line positions (pixels), compute all gap-time fields.
    """
    from .image_processing import pixel_to_phase_deg

    left_phase  = pixel_to_phase_deg(left_line_pixel,  x_left, x_right)
    right_phase = pixel_to_phase_deg(right_line_pixel, x_left, x_right)
    gap_angle   = right_phase - left_phase

    if gap_angle <= 0:
        return {
            "left_line_pixel":  left_line_pixel,
            "right_line_pixel": right_line_pixel,
            "left_phase_deg":   round(left_phase, 4),
            "right_phase_deg":  round(right_phase, 4),
            "gap_angle_deg":    round(gap_angle, 4),
            "gap_time_ms":      None,
            "gap_time_band":    "Invalid",
            "severity_by_gap_time": "Invalid",
            "gap_measurement_status": "invalid_lines",
        }

    gap_ms   = gap_angle_to_ms(gap_angle)
    band     = gap_time_band(gap_ms)
    severity = severity_from_gap_and_source(pd_source_type, gap_ms)

    # determine if lines were manually adjusted vs auto accepted
    status = "auto_accepted"
    if auto_gap_result:
        auto_left  = auto_gap_result.get("left_line_x", left_line_pixel)
        auto_right = auto_gap_result.get("right_line_x", right_line_pixel)
        if abs(left_line_pixel - auto_left) > 2 or abs(right_line_pixel - auto_right) > 2:
            status = "manually_adjusted"
    else:
        status = "manual_or_fallback"

    return {
        "left_line_pixel":  left_line_pixel,
        "right_line_pixel": right_line_pixel,
        "left_phase_deg":   round(left_phase, 4),
        "right_phase_deg":  round(right_phase, 4),
        "gap_angle_deg":    round(gap_angle, 4),
        "gap_time_ms":      round(gap_ms, 4),
        "gap_time_band":    band,
        "severity_by_gap_time":    severity,
        "gap_measurement_status":  status,
    }

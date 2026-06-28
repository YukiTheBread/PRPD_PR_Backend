"""
PRPD Diagnostics Backend — Single-File Workflow
Flask app (production: swap to FastAPI + uvicorn when keras is available on server)

Endpoints:
  POST /api/v1/analyze          — upload 1-2 images, run full pipeline, return JSON + preview images
  POST /api/v1/calibrate        — re-run calibration only (with optional manual override)
  POST /api/v1/gaptime          — compute gap-time from confirmed calibration + optional manual lines
  POST /api/v1/confirm          — save confirmed result (in-memory for demo; real: DB write)
  GET  /api/v1/health           — health check + model availability
  GET  /                        — interactive HTML test UI (temporary, until Next.js frontend exists)
"""

import os
import sys
import json
import uuid
import traceback
import io
import base64
from datetime import datetime

import numpy as np
import cv2
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory, render_template_string

# ── path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from utils.image_processing import (
    detect_prpd_plot_frame,
    detect_gap_lines_rule_based,
    run_internal_sanity_check,
    pixel_to_phase_deg,
    phase_deg_to_pixel,
)
from utils.decision_logic import (
    classify_prpd_only,
    classify_hybrid,
    select_pd_source,
    compute_gap_time_result,
    gap_angle_to_ms,
    gap_time_band,
    severity_from_gap_and_source,
    CONFIDENCE_THRESHOLD,
    TOPCLASS_THRESHOLD,
)
from utils.visualization import (
    draw_calibration_overlay,
    draw_gap_time_overlay,
    draw_prediction_overlay,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB

# in-memory confirmed results store (demo only — replace with DB)
_confirmed_results: dict = {}

KERAS_AVAILABLE = False
_models_loaded = False


def _try_load_models():
    """Attempt to load Keras models; set KERAS_AVAILABLE flag."""
    global KERAS_AVAILABLE, _models_loaded
    if _models_loaded:
        return KERAS_AVAILABLE
    _models_loaded = True
    try:
        from utils.model_loader import (
            get_prpd_only_model, get_prpd_tf_model, get_gap_model
        )
        get_prpd_only_model()
        get_prpd_tf_model()
        get_gap_model()
        KERAS_AVAILABLE = True
        print("[startup] All 3 Keras models loaded successfully.")
    except Exception as e:
        KERAS_AVAILABLE = False
        print(f"[startup] Keras not available — running in mock mode: {e}")
    return KERAS_AVAILABLE


def _read_image(file_storage) -> np.ndarray:
    """Read uploaded file into RGB numpy array."""
    data = file_storage.read()
    arr  = np.frombuffer(data, dtype=np.uint8)
    bgr  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Cannot decode image — unsupported format or corrupted file")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _mock_predict_prpd_only(img_rgb: np.ndarray) -> dict:
    """
    Mock prediction when Keras is not available.
    Returns deterministic scores based on image mean color.
    """
    mean = img_rgb.mean(axis=(0, 1))
    r, g, b = float(mean[0]), float(mean[1]), float(mean[2])
    total = r + g + b + 1e-6
    corona   = round(min(99, (r / total) * 180), 1)
    surface  = round(min(99, (g / total) * 160), 1)
    internal = round(min(99, (b / total) * 150), 1)
    return {"corona": corona, "surface": surface, "internal": internal}


def _mock_predict_gap(img_rgb: np.ndarray, x_left: int, x_right: int) -> dict:
    """
    Mock gap line prediction — places lines at 30% and 70% of plot width.
    """
    width = x_right - x_left
    left_x  = x_left + int(width * 0.30)
    right_x = x_left + int(width * 0.70)
    return {"left_line_x": left_x, "right_line_x": right_x}


def _run_predict_prpd(img_rgb: np.ndarray, n_files: int) -> tuple:
    """
    Run PD classification model.
    Returns (scores_dict, model_used)
    """
    if not KERAS_AVAILABLE:
        scores = _mock_predict_prpd_only(img_rgb)
        return scores, "mock"

    from utils.model_loader import get_prpd_only_model, preprocess_image
    batch = preprocess_image(img_rgb)
    model = get_prpd_only_model()
    pred  = model.predict(batch, verbose=0)[0]
    scores = {
        "corona":   round(float(pred[0]) * 100, 2),
        "surface":  round(float(pred[1]) * 100, 2),
        "internal": round(float(pred[2]) * 100, 2),
    }
    return scores, "PRPD_2_Only"


def _run_predict_gap_ai(img_rgb: np.ndarray, x_left: int, x_right: int, img_h: int) -> dict:
    """
    Run auto gap-time AI model.
    Returns dict with left_line_x, right_line_x.
    """
    if not KERAS_AVAILABLE:
        return _mock_predict_gap(img_rgb, x_left, x_right)

    from utils.model_loader import get_gap_model, preprocess_image
    batch = preprocess_image(img_rgb)
    model = get_gap_model()
    pred  = model.predict(batch, verbose=0)[0]   # [left_norm, right_norm]
    width = x_right - x_left
    left_x  = x_left + int(float(pred[0]) * width)
    right_x = x_left + int(float(pred[1]) * width)
    return {"left_line_x": left_x, "right_line_x": right_x}


# ── helpers ───────────────────────────────────────────────────────────────────

def _full_pipeline(
    img_rgb: np.ndarray,
    img_bgr: np.ndarray,
    n_files: int,
    record_id: str,
    calib_override: dict = None,
) -> dict:
    """
    Run the complete analysis pipeline and return structured result.
    calib_override: optional dict with x_left, x_right, y_top, y_bottom from user.
    """
    h, w = img_rgb.shape[:2]

    # ── step 1: calibration ───────────────────────────────────────────────────
    if calib_override:
        x_left   = int(calib_override["x_left"])
        x_right  = int(calib_override["x_right"])
        y_top    = int(calib_override["y_top"])
        y_bottom = int(calib_override["y_bottom"])
        detection_status = "user_overridden"
    else:
        x_left, x_right, y_top, y_bottom, detection_status, _ = detect_prpd_plot_frame(img_bgr)

    # reference phase pixels
    def p2x(deg): return int(phase_deg_to_pixel(deg, x_left, x_right))

    calibration = {
        "x_left_0deg":    x_left,
        "x_right_360deg": x_right,
        "y_top_plot":     y_top,
        "y_bottom_plot":  y_bottom,
        "image_width":    w,
        "image_height":   h,
        "detection_status": detection_status,
        "phase_reference_pixels": {
            "x90":  p2x(90),
            "x180": p2x(180),
            "x270": p2x(270),
        },
    }

    # ── step 2: AI prediction ────────────────────────────────────────────────
    scores, model_used = _run_predict_prpd(img_rgb, n_files)

    # ── step 3: sanity check (needed for Internal borderline) ─────────────────
    sanity = run_internal_sanity_check(img_bgr, x_left, x_right, y_top, y_bottom)

    # ── step 4: classify ────────────────────────────────────────────────────
    if n_files == 2:
        classification = classify_hybrid(scores)
    else:
        classification = classify_prpd_only(scores, sanity)

    # ── step 5: PD source ───────────────────────────────────────────────────
    pd_source = select_pd_source(scores)

    # ── step 6: gap-time (rule-based auto) ──────────────────────────────────
    auto_gap_result, gap_status = detect_gap_lines_rule_based(
        img_bgr, x_left, x_right, y_top, y_bottom
    )

    # ── step 7: AI gap suggestion ────────────────────────────────────────────
    ai_gap_result = _run_predict_gap_ai(img_rgb, x_left, x_right, h)

    # ── step 8: compute gap-time from auto result ─────────────────────────────
    if auto_gap_result:
        gap_time_data = compute_gap_time_result(
            auto_gap_result["left_line_x"],
            auto_gap_result["right_line_x"],
            x_left, x_right,
            pd_source["pd_source_type"],
            auto_gap_result,
        )
    else:
        gap_time_data = {
            "left_line_pixel": None,
            "right_line_pixel": None,
            "left_phase_deg": None,
            "right_phase_deg": None,
            "gap_angle_deg": None,
            "gap_time_ms": None,
            "gap_time_band": "Not measurable",
            "severity_by_gap_time": "Not measurable",
            "gap_measurement_status": gap_status,
        }

    # ── step 9: generate preview images ──────────────────────────────────────
    calib_img_b64 = draw_calibration_overlay(
        img_rgb, x_left, x_right, y_top, y_bottom,
        detection_status=detection_status, record_id=record_id,
    )

    pred_img_b64 = draw_prediction_overlay(
        img_rgb, x_left, x_right, y_top, y_bottom,
        final_result=classification["final_result"],
        scores=scores, record_id=record_id,
    )

    gap_img_b64 = draw_gap_time_overlay(
        img_rgb, x_left, x_right, y_top, y_bottom,
        left_line_x=auto_gap_result["left_line_x"] if auto_gap_result else x_left + (x_right - x_left) // 3,
        right_line_x=auto_gap_result["right_line_x"] if auto_gap_result else x_left + 2 * (x_right - x_left) // 3,
        gap_time_ms=gap_time_data.get("gap_time_ms"),
        gap_angle_deg=gap_time_data.get("gap_angle_deg") or 0.0,
        severity=gap_time_data.get("severity_by_gap_time", "Not measurable"),
        pd_source_type=pd_source["pd_source_type"],
        auto_gap_result=auto_gap_result,
        record_id=record_id,
    )

    return {
        "record_id":    record_id,
        "timestamp":    datetime.utcnow().isoformat() + "Z",
        "n_files":      n_files,
        "model_used":   model_used,

        "calibration":  calibration,

        "ai_scores": {
            "corona":   scores["corona"],
            "surface":  scores["surface"],
            "internal": scores["internal"],
        },

        "classification": {
            "final_result":         classification["final_result"],
            "status":               classification["status"],
            "decision_rule":        classification["decision_rule"],
            "non_identified_percent": classification.get("non_identified_percent"),
            "rule_rejected":        classification.get("rule_rejected", False),
            "needs_sanity_check":   classification.get("needs_sanity_check", False),
        },

        "sanity_check": {
            "internal_ok":    sanity["internal_ok"],
            "upper_lower_ok": sanity.get("upper_lower_ok"),
            "left_right_ok":  sanity.get("left_right_ok"),
            "ratios":         sanity.get("ratios", {}),
        },

        "pd_source": {
            "pd_rule_class":  pd_source["pd_rule_class"],
            "pd_source_type": pd_source["pd_source_type"],
            "is_strong_rule": pd_source["is_strong_rule"],
            "rule_no":        pd_source["rule_no"],
            "rule_text":      pd_source["rule_text"],
        },

        "gap_time": {
            **gap_time_data,
            "auto_detection_status":  gap_status,
            "detected_case":          auto_gap_result.get("detected_case") if auto_gap_result else gap_status,
            "positive_x_range_pixel": auto_gap_result.get("positive_x_range_pixel") if auto_gap_result else None,
            "negative_x_range_pixel": auto_gap_result.get("negative_x_range_pixel") if auto_gap_result else None,
            "positive_x_range_phase": auto_gap_result.get("positive_x_range_phase") if auto_gap_result else None,
            "negative_x_range_phase": auto_gap_result.get("negative_x_range_phase") if auto_gap_result else None,
            "ai_gap_suggestion": {
                "left_line_x":  ai_gap_result["left_line_x"],
                "right_line_x": ai_gap_result["right_line_x"],
                "left_phase_deg":  round(pixel_to_phase_deg(ai_gap_result["left_line_x"], x_left, x_right), 2),
                "right_phase_deg": round(pixel_to_phase_deg(ai_gap_result["right_line_x"], x_left, x_right), 2),
            },
        },

        "preview_images": {
            "calibration": calib_img_b64,
            "prediction":  pred_img_b64,
            "gap_time":    gap_img_b64,
        },
    }


# ── routes ────────────────────────────────────────────────────────────────────

@app.route("/api/v1/health")
def health():
    _try_load_models()
    return jsonify({
        "status": "ok",
        "keras_available": KERAS_AVAILABLE,
        "models": {
            "prpd_only": os.path.exists(os.path.join(os.path.dirname(__file__), "models", "PRPD_2_Only_best.keras")),
            "prpd_tf":   os.path.exists(os.path.join(os.path.dirname(__file__), "models", "PRPD_TF_1_sigmoid_best.keras")),
            "gap_time":  os.path.exists(os.path.join(os.path.dirname(__file__), "models", "auto_gap_time_abstract_v1.keras")),
        },
        "mode": "keras" if KERAS_AVAILABLE else "mock",
        "timestamp": datetime.utcnow().isoformat() + "Z",
    })


@app.route("/api/v1/analyze", methods=["POST"])
def analyze():
    """
    Main endpoint — single-file workflow.

    Form fields:
      prpd_image  (required) — PRPD image file (.jpg/.png)
      tf_image    (optional) — TF map image file (triggers hybrid model)
      record_id   (optional) — custom record ID string
      consent     (optional) — "true" / "false"

    Returns JSON with full analysis + base64 preview images.
    """
    _try_load_models()

    if "prpd_image" not in request.files:
        return jsonify({"error": "prpd_image is required"}), 400

    try:
        prpd_file = request.files["prpd_image"]
        tf_file   = request.files.get("tf_image")
        record_id = request.form.get("record_id") or str(uuid.uuid4())[:8].upper()
        consent   = request.form.get("consent", "false").lower() == "true"
        n_files   = 2 if tf_file else 1

        prpd_rgb = _read_image(prpd_file)
        prpd_bgr = cv2.cvtColor(prpd_rgb, cv2.COLOR_RGB2BGR)

        result = _full_pipeline(prpd_rgb, prpd_bgr, n_files, record_id)
        result["consent_for_training"] = consent

        return jsonify(result)

    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": "Internal server error", "detail": str(e)}), 500


@app.route("/api/v1/calibrate", methods=["POST"])
def calibrate():
    """
    Re-run or override calibration only.

    Form fields:
      prpd_image              — image file
      x_left / x_right / y_top / y_bottom  — optional manual overrides (int)
    """
    _try_load_models()
    if "prpd_image" not in request.files:
        return jsonify({"error": "prpd_image is required"}), 400

    try:
        prpd_rgb = _read_image(request.files["prpd_image"])
        prpd_bgr = cv2.cvtColor(prpd_rgb, cv2.COLOR_RGB2BGR)
        h, w = prpd_rgb.shape[:2]

        override_keys = ["x_left", "x_right", "y_top", "y_bottom"]
        has_override  = all(k in request.form for k in override_keys)

        if has_override:
            x_left   = int(request.form["x_left"])
            x_right  = int(request.form["x_right"])
            y_top    = int(request.form["y_top"])
            y_bottom = int(request.form["y_bottom"])
            detection_status = "user_overridden"
        else:
            x_left, x_right, y_top, y_bottom, detection_status, _ = detect_prpd_plot_frame(prpd_bgr)

        def p2x(deg): return int(phase_deg_to_pixel(deg, x_left, x_right))

        calib_img_b64 = draw_calibration_overlay(
            prpd_rgb, x_left, x_right, y_top, y_bottom,
            detection_status=detection_status,
        )

        return jsonify({
            "x_left_0deg":    x_left,
            "x_right_360deg": x_right,
            "y_top_plot":     y_top,
            "y_bottom_plot":  y_bottom,
            "image_width":    w,
            "image_height":   h,
            "detection_status": detection_status,
            "phase_reference_pixels": {
                "x90": p2x(90), "x180": p2x(180), "x270": p2x(270),
            },
            "preview_image": calib_img_b64,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/v1/gaptime", methods=["POST"])
def gaptime():
    """
    Compute gap-time from confirmed calibration.
    Optionally accepts manually adjusted gap line positions.

    Form fields:
      prpd_image                  — image
      x_left, x_right, y_top, y_bottom  — confirmed calibration (required)
      left_line_pixel             — optional manual left gap line (int)
      right_line_pixel            — optional manual right gap line (int)
      pd_source_type              — e.g. "Floating / Corona / Bad contact"
    """
    _try_load_models()
    if "prpd_image" not in request.files:
        return jsonify({"error": "prpd_image is required"}), 400

    try:
        prpd_rgb = _read_image(request.files["prpd_image"])
        prpd_bgr = cv2.cvtColor(prpd_rgb, cv2.COLOR_RGB2BGR)

        x_left   = int(request.form.get("x_left",   0))
        x_right  = int(request.form.get("x_right",  prpd_rgb.shape[1]))
        y_top    = int(request.form.get("y_top",    0))
        y_bottom = int(request.form.get("y_bottom", prpd_rgb.shape[0]))
        pd_source_type = request.form.get("pd_source_type", "Unknown")

        # run rule-based auto detection first (for reference)
        auto_gap_result, gap_status = detect_gap_lines_rule_based(
            prpd_bgr, x_left, x_right, y_top, y_bottom
        )

        # use manual lines if provided, else use auto
        if "left_line_pixel" in request.form and "right_line_pixel" in request.form:
            left_line_pixel  = int(request.form["left_line_pixel"])
            right_line_pixel = int(request.form["right_line_pixel"])
        elif auto_gap_result:
            left_line_pixel  = auto_gap_result["left_line_x"]
            right_line_pixel = auto_gap_result["right_line_x"]
        else:
            return jsonify({
                "error": "Cannot detect gap lines automatically",
                "auto_detection_status": gap_status,
                "not_measurable": True,
            }), 200

        gap_data = compute_gap_time_result(
            left_line_pixel, right_line_pixel,
            x_left, x_right, pd_source_type, auto_gap_result,
        )

        gap_img_b64 = draw_gap_time_overlay(
            prpd_rgb, x_left, x_right, y_top, y_bottom,
            left_line_x=left_line_pixel, right_line_x=right_line_pixel,
            gap_time_ms=gap_data.get("gap_time_ms"),
            gap_angle_deg=gap_data.get("gap_angle_deg") or 0.0,
            severity=gap_data.get("severity_by_gap_time", "Not measurable"),
            pd_source_type=pd_source_type,
            auto_gap_result=auto_gap_result,
        )

        return jsonify({
            **gap_data,
            "auto_detection_status": gap_status,
            "detected_case": auto_gap_result.get("detected_case") if auto_gap_result else gap_status,
            "positive_x_range_pixel": auto_gap_result.get("positive_x_range_pixel") if auto_gap_result else None,
            "negative_x_range_pixel": auto_gap_result.get("negative_x_range_pixel") if auto_gap_result else None,
            "preview_image": gap_img_b64,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/v1/confirm", methods=["POST"])
def confirm():
    """
    Save user-confirmed result.
    Accepts JSON body with the full result + reviewer info.
    In production: write to PostgreSQL via Prisma/Drizzle.
    """
    try:
        body = request.get_json(force=True)
        if not body:
            return jsonify({"error": "JSON body required"}), 400

        record_id = body.get("record_id") or str(uuid.uuid4())[:8].upper()
        body["confirmed_at"] = datetime.utcnow().isoformat() + "Z"
        body["confirmation_id"] = str(uuid.uuid4())

        _confirmed_results[record_id] = body

        return jsonify({
            "status": "confirmed",
            "record_id": record_id,
            "confirmation_id": body["confirmation_id"],
            "confirmed_at": body["confirmed_at"],
            "total_confirmed": len(_confirmed_results),
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/v1/results", methods=["GET"])
def list_results():
    """List all confirmed results (for demo/export)."""
    results = []
    for rid, data in _confirmed_results.items():
        results.append({
            "record_id": rid,
            "final_result": data.get("classification", {}).get("final_result"),
            "severity": data.get("gap_time", {}).get("severity_by_gap_time"),
            "reviewer_name": data.get("reviewer_name"),
            "confirmed_at": data.get("confirmed_at"),
        })
    return jsonify({"total": len(results), "results": results})


# ── temporary test UI ─────────────────────────────────────────────────────────

TEST_UI_HTML = """<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="UTF-8">
<title>PRPD Backend — Test UI</title>
<style>
  *{box-sizing:border-box;font-family:'Segoe UI','Sarabun',sans-serif;}
  body{margin:0;background:#f4f6f8;color:#1b1f23;font-size:14px;}
  header{background:#1F4E78;color:#fff;padding:12px 20px;font-size:16px;font-weight:600;}
  header span{font-size:11px;opacity:.75;margin-left:10px;}
  main{max-width:1100px;margin:0 auto;padding:20px;}
  .card{background:#fff;border:1px solid #e0e3e7;border-radius:8px;padding:16px 20px;margin-bottom:16px;}
  .card h2{font-size:14px;font-weight:600;color:#1F4E78;margin:0 0 10px;}
  .badge{display:inline-block;padding:2px 9px;border-radius:10px;font-size:11px;font-weight:600;}
  .badge-warn{background:#FBF0DC;color:#A6650A;}
  .badge-ok{background:#E4F3E6;color:#1E7A34;}
  .badge-err{background:#FBE7E5;color:#B3261E;}
  label{display:block;font-size:12px;font-weight:600;color:#444;margin-bottom:4px;}
  input[type=file],input[type=text],select{width:100%;padding:6px 8px;border:1px solid #ccc;border-radius:5px;font-size:13px;margin-bottom:10px;}
  .btn{border:none;border-radius:6px;padding:8px 18px;font-size:13px;font-weight:600;cursor:pointer;color:#fff;background:#1F4E78;}
  .btn:hover{background:#163a5c;}
  .btn:disabled{opacity:.4;cursor:not-allowed;}
  .row{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;}
  img.preview{width:100%;border:1px solid #ccc;border-radius:4px;display:block;}
  pre{background:#1b1f23;color:#d4e0f0;padding:12px;border-radius:6px;font-size:11px;overflow:auto;max-height:400px;}
  .kv{border-collapse:collapse;width:100%;font-size:12.5px;}
  .kv td{padding:4px 6px;border-bottom:1px solid #eee;}
  .kv td:first-child{color:#555;width:40%;}
  .conf-bar-bg{background:#eceff1;border-radius:4px;height:12px;overflow:hidden;margin:2px 0;}
  .conf-bar{height:100%;border-radius:4px;}
  #statusMsg{font-size:12px;color:#555;margin:8px 0;}
</style>
</head>
<body>
<header>PRPD Diagnostics — Backend Test UI <span>(ชั่วคราว — แทน Next.js frontend)</span></header>
<main>

<div class="card">
  <h2>Health Check</h2>
  <div id="healthResult"><button class="btn" onclick="checkHealth()">Check /api/v1/health</button></div>
</div>

<div class="card">
  <h2>Analyze — Single File Workflow</h2>
  <label>PRPD Image (required)</label>
  <input type="file" id="prpdFile" accept="image/*">
  <label>TF Map Image (optional — triggers hybrid model)</label>
  <input type="file" id="tfFile" accept="image/*">
  <label>Record ID (optional)</label>
  <input type="text" id="recordId" placeholder="เว้นว่างให้ระบบสร้างให้">
  <label>
    <input type="checkbox" id="consentChk">
    &nbsp;ยินยอมให้เก็บภาพเพื่อ training
  </label>
  <br>
  <button class="btn" id="analyzeBtn" onclick="analyze()">Analyze</button>
  <div id="statusMsg"></div>
</div>

<div id="resultSection" style="display:none;">

  <div class="card">
    <h2>Preview Images</h2>
    <div class="row">
      <div>
        <div style="font-size:11px;color:#777;margin-bottom:4px;">Calibration frame</div>
        <img class="preview" id="calibImg">
      </div>
      <div>
        <div style="font-size:11px;color:#777;margin-bottom:4px;">AI prediction overlay</div>
        <img class="preview" id="predImg">
      </div>
      <div>
        <div style="font-size:11px;color:#777;margin-bottom:4px;">Gap-time detection</div>
        <img class="preview" id="gapImg">
      </div>
    </div>
  </div>

  <div class="card">
    <h2>AI Scores</h2>
    <div id="scoresPanel"></div>
    <div id="classResult" style="margin-top:10px;"></div>
  </div>

  <div class="card">
    <h2>Calibration</h2>
    <table class="kv" id="calibTable"></table>
  </div>

  <div class="card">
    <h2>Gap-Time</h2>
    <table class="kv" id="gapTable"></table>
  </div>

  <div class="card">
    <h2>PD Source</h2>
    <table class="kv" id="pdSourceTable"></table>
  </div>

  <div class="card">
    <h2>Full JSON Response</h2>
    <pre id="rawJson"></pre>
  </div>
</div>

</main>
<script>
const COLORS = {Corona:'#E07B39',Surface:'#3E8E7E',Internal:'#6457A6','Non-identified':'#888888','Mixed PD Suspected':'#C0392B'};

async function checkHealth(){
  const r = await fetch('/api/v1/health');
  const d = await r.json();
  const mode = d.keras_available ? '<span class="badge badge-ok">keras ready</span>' : '<span class="badge badge-warn">mock mode (keras not installed)</span>';
  document.getElementById('healthResult').innerHTML = `<p>${mode} &nbsp; Status: <b>${d.status}</b></p>
  <p style="font-size:12px;">Models on disk: PRPD_only=${d.models.prpd_only} | PRPD_TF=${d.models.prpd_tf} | gap_time=${d.models.gap_time}</p>`;
}

async function analyze(){
  const prpdFile = document.getElementById('prpdFile').files[0];
  if(!prpdFile){alert('กรุณาเลือกไฟล์ภาพ PRPD ก่อน');return;}
  const btn = document.getElementById('analyzeBtn');
  btn.disabled = true;
  document.getElementById('statusMsg').textContent = 'กำลังวิเคราะห์...';
  document.getElementById('resultSection').style.display='none';

  const fd = new FormData();
  fd.append('prpd_image', prpdFile);
  const tfFile = document.getElementById('tfFile').files[0];
  if(tfFile) fd.append('tf_image', tfFile);
  const rid = document.getElementById('recordId').value.trim();
  if(rid) fd.append('record_id', rid);
  fd.append('consent', document.getElementById('consentChk').checked ? 'true' : 'false');

  try{
    const r = await fetch('/api/v1/analyze', {method:'POST', body:fd});
    const d = await r.json();
    if(d.error){alert('Error: '+d.error);return;}
    renderResult(d);
    document.getElementById('statusMsg').textContent = 'วิเคราะห์เสร็จสิ้น — record_id: '+d.record_id;
  }catch(e){
    document.getElementById('statusMsg').textContent = 'Error: '+e;
  }finally{btn.disabled=false;}
}

function renderResult(d){
  document.getElementById('calibImg').src = 'data:image/png;base64,'+d.preview_images.calibration;
  document.getElementById('predImg').src  = 'data:image/png;base64,'+d.preview_images.prediction;
  document.getElementById('gapImg').src   = 'data:image/png;base64,'+d.preview_images.gap_time;

  const scores = d.ai_scores;
  const FILL = {corona:'#E07B39',surface:'#3E8E7E',internal:'#6457A6'};
  document.getElementById('scoresPanel').innerHTML = Object.entries(scores).map(([k,v])=>`
    <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
      <div style="width:72px;font-size:12px;font-weight:600;">${k.charAt(0).toUpperCase()+k.slice(1)}</div>
      <div class="conf-bar-bg" style="flex:1;"><div class="conf-bar" style="width:${v}%;background:${FILL[k]};"></div></div>
      <div style="width:44px;text-align:right;font-size:12px;">${v.toFixed(1)}%</div>
    </div>`).join('');

  const cls = d.classification;
  const clsColor = COLORS[cls.final_result]||'#333';
  document.getElementById('classResult').innerHTML = `
    <div style="background:#f7f9fa;border-left:4px solid ${clsColor};padding:8px 12px;border-radius:0 6px 6px 0;">
      <span style="font-size:16px;font-weight:700;color:${clsColor};">${cls.final_result}</span>
      <span style="font-size:11px;color:#777;margin-left:8px;">${cls.status}</span>
      <p style="font-size:12px;color:#555;margin:4px 0 0;">${cls.decision_rule}</p>
    </div>`;

  const cal = d.calibration;
  document.getElementById('calibTable').innerHTML = [
    ['Detection status', `<b>${cal.detection_status}</b>`],
    ['x_left (0°)', cal.x_left_0deg+' px'],
    ['x_right (360°)', cal.x_right_360deg+' px'],
    ['y_top', cal.y_top_plot+' px'],
    ['y_bottom', cal.y_bottom_plot+' px'],
    ['Image size', `${cal.image_width} × ${cal.image_height}`],
  ].map(([k,v])=>`<tr><td>${k}</td><td>${v}</td></tr>`).join('');

  const gt = d.gap_time;
  const sev = gt.severity_by_gap_time||'—';
  const sevColor = sev==='High'||sev==='Critical'?'#B3261E':sev==='Moderate'?'#A6650A':'#1E7A34';
  document.getElementById('gapTable').innerHTML = [
    ['Auto status', gt.auto_detection_status],
    ['Gap angle', (gt.gap_angle_deg!=null?gt.gap_angle_deg.toFixed(2)+'°':'—')],
    ['Gap time', (gt.gap_time_ms!=null?gt.gap_time_ms.toFixed(2)+' ms':'Not measurable')],
    ['Band', gt.gap_time_band||'—'],
    ['Severity', `<b style="color:${sevColor}">${sev}</b>`],
    ['Measurement status', gt.gap_measurement_status||'—'],
    ['PD source type', d.pd_source.pd_source_type],
  ].map(([k,v])=>`<tr><td>${k}</td><td>${v}</td></tr>`).join('');

  const ps = d.pd_source;
  document.getElementById('pdSourceTable').innerHTML = [
    ['PD rule class', ps.pd_rule_class],
    ['PD source type', ps.pd_source_type],
    ['Strong rule', ps.is_strong_rule?'<span class="badge badge-ok">Yes</span>':'<span class="badge badge-warn">No — ยืนยันโดยมนุษย์</span>'],
    ['Rule no.', ps.rule_no],
    ['Rule text', ps.rule_text],
  ].map(([k,v])=>`<tr><td>${k}</td><td>${v}</td></tr>`).join('');

  const copy = JSON.parse(JSON.stringify(d));
  delete copy.preview_images;
  document.getElementById('rawJson').textContent = JSON.stringify(copy, null, 2);
  document.getElementById('resultSection').style.display='block';
}

checkHealth();
</script>
</body>
</html>"""


@app.route("/")
def index():
    return TEST_UI_HTML


@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "File too large — max 32 MB"}), 413


if __name__ == "__main__":
    _try_load_models()
    port = int(os.environ.get("PORT", 8000))
    print(f"\n PRPD Backend running at http://localhost:{port}")
    print(f" Keras available: {KERAS_AVAILABLE}")
    print(f" Test UI: http://localhost:{port}/\n")
    app.run(host="0.0.0.0", port=port, debug=False)

"""
Model loader — lazy-loads Keras 3 models on first request.
Supports PRPD_2_Only (single PRPD), PRPD_TF_1 (hybrid PRPD+TF), auto_gap_time.
"""

import os
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

# model registry
_PATHS = {
    "prpd_only":  os.path.join(MODEL_DIR, "PRPD_2_Only_best.keras"),
    "prpd_tf":    os.path.join(MODEL_DIR, "PRPD_TF_1_sigmoid_best.keras"),
    "gap_time":   os.path.join(MODEL_DIR, "auto_gap_time_abstract_v1.keras"),
}

_loaded: dict = {}

# ── constants from Colab code ──────────────────────────────────────────────────
IMG_SIZE          = (224, 224)
CONFIDENCE_THRESHOLD   = 85.0   # % — below this → Non-identified (strict mode)
TOPCLASS_THRESHOLD     = 30.0   # % — below this → Non-identified (loose mode)
INTERNAL_HIGH_CONF     = 95.0   # % — Internal requires this to skip sanity check
CYCLE_TIME_MS          = 20.0   # 50 Hz mains


def _load(key: str):
    """Lazy-load a model; raises RuntimeError if keras not installed."""
    if key in _loaded:
        return _loaded[key]
    try:
        import keras  # keras 3.x  (pip install keras)
    except ImportError:
        raise RuntimeError(
            "keras is not installed. Run: pip install keras tensorflow-cpu"
        )
    path = _PATHS[key]
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    model = keras.models.load_model(path, compile=False)
    _loaded[key] = model
    return model


def get_prpd_only_model():
    return _load("prpd_only")

def get_prpd_tf_model():
    return _load("prpd_tf")

def get_gap_model():
    return _load("gap_time")


def preprocess_image(img_array: np.ndarray) -> np.ndarray:
    """
    Resize to 224×224, normalize to [0,1], add batch dim.
    Input: H×W×3 uint8 numpy array (RGB).
    Output: (1, 224, 224, 3) float32.
    """
    from PIL import Image
    pil = Image.fromarray(img_array).resize(IMG_SIZE, Image.BILINEAR)
    arr = np.array(pil, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

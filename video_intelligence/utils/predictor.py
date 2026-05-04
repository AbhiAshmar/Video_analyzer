"""
Model inference utilities for Video Intelligence Testing System
"""

import os
import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def _load(name):
    path = os.path.join(MODEL_DIR, f"{name}.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


def _safe_encode(value, encoder: LabelEncoder):
    """Encode a single value; return -1 if unseen."""
    val = str(value)
    if val in encoder.classes_:
        return int(encoder.transform([val])[0])
    return -1  # unknown class → model handles as outlier


def _confidence(pred_val, min_val, max_val, base=75):
    """Heuristic confidence: higher = more central prediction."""
    mid = (min_val + max_val) / 2
    spread = max_val - min_val if max_val != min_val else 1
    distance = abs(pred_val - mid) / spread
    conf = base - distance * 30 + np.random.uniform(-3, 3)
    return round(float(np.clip(conf, 55, 95)), 1)


def _fmt(value, label="value", is_int=False, conf_range=(0, 100), base_conf=75):
    v = int(round(value)) if is_int else round(float(value), 2)
    c = _confidence(value, conf_range[0], conf_range[1], base_conf)
    return {"value": v, "confidence": f"{c}%"}


# ─────────────────────────────────────────────
# MOVIE PREDICTOR
# ─────────────────────────────────────────────
def predict_movie(genre, duration, demographics, platform, ott_platform=None, theme=None):
    model    = _load("movie_model")
    encoders = _load("movie_encoders")
    plat     = ott_platform or platform

    # Detect whether the new real-data model (view_tier) or old model is loaded
    try:
        view_tier_midpoints = _load("movie_view_tiers")
        # {"Low": 250000, "Medium": 2500000, "High": 12000000, "Viral": 50000000}
    except Exception:
        view_tier_midpoints = None

    try:
        log_targets = _load("movie_log_targets")
    except Exception:
        log_targets = []

    # Detect new real-data model by presence of movie_view_tiers.pkl
    try:
        feature_cols = _load("movie_features")
        use_new_model = True
    except Exception:
        feature_cols = None
        use_new_model = False

    if use_new_model and feature_cols is not None:
        # Build feature vector dynamically from saved feature_cols list
        # so it always matches whatever the model was trained on.
        dur = float(duration)
        feature_defaults = {
            "duration":     dur,
            "genre":        _safe_encode(genre,             encoders.get("genre",        encoders[list(encoders.keys())[0]])),
            "theme":        _safe_encode(theme or "Good vs Evil", encoders.get("theme",  encoders[list(encoders.keys())[0]])),
            "demographics": _safe_encode(demographics,      encoders.get("demographics", encoders[list(encoders.keys())[0]])),
            "ott_platform": _safe_encode(plat,              encoders.get("ott_platform", encoders[list(encoders.keys())[0]])),
            "subs_log":     5.0,    # neutral default (log ~148 subs)
            "likes_log":    7.0,    # neutral default (log ~1096 likes)
            "comments_log": 5.0,    # neutral default (log ~148 comments)
        }
        X = np.array([[feature_defaults.get(col, 0.0) for col in feature_cols]], dtype=float)
    elif "ott_platform" in encoders:
        # Old model with ott_platform encoder — 6 features
        dur = float(duration)
        if dur < 60:
            dur_bin = "Short"
        elif dur <= 150:
            dur_bin = "Medium"
        else:
            dur_bin = "Long"
        X = np.array([[
            dur,
            _safe_encode(dur_bin,            encoders.get("duration_bin", encoders["genre"])),
            _safe_encode(genre,              encoders["genre"]),
            _safe_encode(theme or "Love",   encoders.get("theme", encoders["genre"])),
            _safe_encode(demographics,       encoders["demographics"]),
            _safe_encode(plat,               encoders["ott_platform"]),
        ]], dtype=float)
        try:
            scaler = _load("movie_scaler")
            X[:, 0] = scaler.transform(X[:, [0]])[:, 0]
        except Exception:
            pass
    else:
        # Old synthetic model — 4 features, no theme
        X = np.array([[
            _safe_encode(genre,        encoders["genre"]),
            _safe_encode(plat,         encoders["platform"]),
            _safe_encode(demographics, encoders["demographics"]),
            float(duration),
        ]])

    preds = model.predict(X)[0]

    # Map model outputs by saved target names when available.
    # This prevents label swaps across model/trainer versions.
    try:
        target_cols = _load("movie_targets")
    except Exception:
        target_cols = []

    canonical_targets = []
    for col in target_cols:
        if col in ("expected_views", "expected_views_log"):
            canonical_targets.append("expected_views")
        else:
            canonical_targets.append(col)
    index_by_name = {name: i for i, name in enumerate(canonical_targets)}

    def _pred(name: str, default_index: int):
        idx = index_by_name.get(name, default_index)
        return preds[idx] if idx < len(preds) else preds[default_index]

    # Convert log-scaled expectations back to raw views
    if "expected_views" in log_targets or "expected_views_log" in log_targets:
        views_raw = np.expm1(_pred("expected_views", 0))
    else:
        views_raw = _pred("expected_views", 0)

    return {
        "expected_views":     _fmt(views_raw, is_int=True, conf_range=(1000, 1e7), base_conf=70),
        "engagement_rate":    _fmt(_pred("engagement_rate", 1), conf_range=(5, 99), base_conf=80),
        "retention_rate":     _fmt(_pred("retention_rate", 2), conf_range=(5, 99), base_conf=82),
        "hook_effectiveness": _fmt(_pred("hook_effectiveness", 3), conf_range=(5, 99), base_conf=78),
        "ctr":                _fmt(_pred("ctr", 4), conf_range=(0.1, 20), base_conf=72),
    }


# ─────────────────────────────────────────────
# AD PREDICTOR
# ─────────────────────────────────────────────
def predict_ad(platform, theme, banner_style, demographics, category, duration):
    model = _load("ad_model")
    encoders = _load("ad_encoders")
    X = np.array([[
        _safe_encode(platform, encoders["platform"]),
        _safe_encode(theme, encoders["theme"]),
        _safe_encode(banner_style, encoders["banner_style"]),
        _safe_encode(demographics, encoders["demographics"]),
        _safe_encode(category, encoders["category"]),
        float(duration),
    ]])
    preds = model.predict(X)[0]
    return {
        "expected_views": _fmt(preds[0], is_int=True, conf_range=(500, 5e6), base_conf=70),
        "hook_effectiveness": _fmt(preds[3], conf_range=(1, 99), base_conf=76),
        "engagement_rate": _fmt(preds[1], conf_range=(1, 99), base_conf=80),
        "retention_rate": _fmt(preds[2], conf_range=(1, 99), base_conf=78),
        "ctr": _fmt(preds[4], conf_range=(0.1, 30), base_conf=74),
    }


# ─────────────────────────────────────────────
# CONCEPT PREDICTOR
# ─────────────────────────────────────────────
def predict_concept(category, theme, platform, demographics, concept_description):
    model = _load("concept_model")
    encoders = _load("concept_encoders")
    concept_length = len(str(concept_description).split())
    X = np.array([[
        _safe_encode(category, encoders["category"]),
        _safe_encode(theme, encoders["theme"]),
        _safe_encode(platform, encoders["platform"]),
        _safe_encode(demographics, encoders["demographics"]),
        float(concept_length),
    ]])
    preds = model.predict(X)[0]
    return {
        "acceptance_score": _fmt(preds[0], conf_range=(1, 100), base_conf=74),
        "market_fit_score": _fmt(preds[1], conf_range=(1, 100), base_conf=76),
        "audience_interest_score": _fmt(preds[2], conf_range=(1, 100), base_conf=73),
        "estimated_views": _fmt(preds[3], is_int=True, conf_range=(100, 2e6), base_conf=68),
    }


# ─────────────────────────────────────────────
# AB PREDICTOR (reuses ad/movie model)
# ─────────────────────────────────────────────
def predict_ab(video_a_meta, video_b_meta, category="Ad"):
    """
    Predict both videos and declare winner.
    Each meta dict should have the same keys as Ad or Movie predictor.
    """
    if category.lower() in ("ad", "advertisement"):
        pred_a = predict_ad(**video_a_meta)
        pred_b = predict_ad(**video_b_meta)
    else:
        pred_a = predict_movie(**video_a_meta)
        pred_b = predict_movie(**video_b_meta)

    # Score = weighted average of engagement, retention, hook, ctr
    def score(pred):
        ev = pred.get("engagement_rate", {}).get("value", 0)
        rv = pred.get("retention_rate", {}).get("value", 0)
        hv = pred.get("hook_effectiveness", {}).get("value", 0)
        cv = pred.get("ctr", {}).get("value", 0)
        return 0.3 * ev + 0.3 * rv + 0.25 * hv + 0.15 * cv

    score_a = score(pred_a)
    score_b = score(pred_b)
    winner = "A" if score_a >= score_b else "B"

    return {
        "winner": winner,
        "score_a": round(score_a, 2),
        "score_b": round(score_b, 2),
        "A": pred_a,
        "B": pred_b,
    }


# ─────────────────────────────────────────────
# UX PREDICTOR
# ─────────────────────────────────────────────
def predict_ux(platform, task_type, session_duration, click_count, scroll_depth, error_rate):
    model = _load("ux_model")
    encoders = _load("ux_encoders")
    X = np.array([[
        _safe_encode(platform, encoders["platform"]),
        _safe_encode(task_type, encoders["task_type"]),
        float(session_duration),
        float(click_count),
        float(scroll_depth),
        float(error_rate),
    ]])
    preds = model.predict(X)[0]
    return {
        "usability_score": _fmt(preds[0], conf_range=(1, 100), base_conf=80),
        "dropoff_rate": _fmt(preds[1], conf_range=(0, 100), base_conf=76),
        "task_success_rate": _fmt(preds[2], conf_range=(0, 100), base_conf=78),
    }

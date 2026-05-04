"""
Pytest suite for core predictor contracts.
Run from repo root: pytest video_intelligence/tests/test_all.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.predictor import predict_movie, predict_ad, predict_concept, predict_ab, predict_ux


MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


def _models_available() -> bool:
    required = [
        "movie_model.pkl",
        "movie_encoders.pkl",
        "ad_model.pkl",
        "ad_encoders.pkl",
        "concept_model.pkl",
        "concept_encoders.pkl",
        "ux_model.pkl",
        "ux_encoders.pkl",
    ]
    return all(os.path.exists(os.path.join(MODEL_DIR, name)) for name in required)


pytestmark = pytest.mark.skipif(
    not _models_available(),
    reason="Model artifacts missing. Run training/setup before tests.",
)


def _assert_video_metrics(payload):
    for metric in [
        "expected_views",
        "hook_effectiveness",
        "engagement_rate",
        "retention_rate",
        "ctr",
    ]:
        assert metric in payload
        assert "value" in payload[metric]
        assert "confidence" in payload[metric]


def test_predict_movie_contract():
    result = predict_movie(
        genre="Action",
        duration=120,
        demographics="18-24",
        platform="Netflix",
        ott_platform="Netflix",
    )
    _assert_video_metrics(result)


def test_predict_ad_contract():
    result = predict_ad(
        platform="Instagram",
        theme="Emotional",
        banner_style="Bold",
        demographics="25-34",
        category="Tech",
        duration=30,
    )
    _assert_video_metrics(result)


def test_predict_concept_contract():
    result = predict_concept(
        category="Tech",
        theme="Innovation",
        platform="YouTube",
        demographics="18-24",
        concept_description=(
            "An AI-powered fitness app for teenagers that personalizes workout plans "
            "using real-time body metrics and gamification."
        ),
    )
    for metric in [
        "acceptance_score",
        "market_fit_score",
        "audience_interest_score",
        "estimated_views",
    ]:
        assert metric in result
        assert "value" in result[metric]
        assert "confidence" in result[metric]


def test_predict_ab_contract():
    result = predict_ab(
        video_a_meta={
            "platform": "Instagram",
            "theme": "Emotional",
            "banner_style": "Bold",
            "demographics": "18-24",
            "category": "Tech",
            "duration": 30,
        },
        video_b_meta={
            "platform": "Instagram",
            "theme": "Emotional",
            "banner_style": "Minimal",
            "demographics": "18-24",
            "category": "Tech",
            "duration": 30,
        },
        category="Ad",
    )
    assert result["winner"] in ("A", "B")
    assert "score_a" in result and "score_b" in result
    _assert_video_metrics(result["A"])
    _assert_video_metrics(result["B"])


def test_predict_ux_contract():
    result = predict_ux(
        platform="Mobile App",
        task_type="Onboarding",
        session_duration=120,
        click_count=25,
        scroll_depth=70,
        error_rate=5,
    )
    for metric in ["usability_score", "dropoff_rate", "task_success_rate"]:
        assert metric in result
        assert "value" in result[metric]
        assert "confidence" in result[metric]

"""
Video Intelligence Testing System — FastAPI
Swagger UI:  http://localhost:8000/docs
ReDoc UI:    http://localhost:8000/redoc

Run:
    uvicorn main:app --reload

All video-based endpoints accept multipart/form-data with an actual video file upload.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, Literal

from utils.predictor import (
    predict_movie,
    predict_ad,
    predict_concept,
    predict_ab,
    predict_ux,
)
from utils.video_extractor import extract_video_features

# ─────────────────────────────────────────────
ALLOWED_VIDEO_TYPES = {
    "video/mp4", "video/mpeg", "video/quicktime",
    "video/x-msvideo", "video/webm", "video/x-matroska",
    "video/3gpp", "application/octet-stream",
}
MAX_VIDEO_MB = 500

app = FastAPI(
    title="Video Intelligence Testing System",
    description="""
## 🎬 AI-Powered Video Content Performance Predictor

Evaluate and predict performance of video content across **5 testing types**.

> All video endpoints use **`multipart/form-data`** — upload a real video file plus metadata fields.

| Endpoint | Video Input | Description |
|----------|-------------|-------------|
|  `/test/movie` | 1 video file | Trailer performance on OTT |
|  `/test/ad` | 1 video file | Ad CTR, engagement, hook |
|  `/test/concept` |  No video | Score an idea before filming |
|  `/test/ab` | **2 video files** | Compare Video A vs B → winner |
|  `/test/ux` | 1 screen recording | Usability, drop-off, task success |

---
All predictions return **value + confidence %**.
""",
    version="3.0.0",
    contact={"name": "Video Intelligence API"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

async def _read_video(file: UploadFile, label: str = "video") -> bytes:
    """Read + validate an uploaded video file."""
    content_type = file.content_type or ""
    if content_type not in ALLOWED_VIDEO_TYPES:
        # Be lenient — only hard-reject clearly wrong types
        if content_type.startswith("image/") or content_type.startswith("text/"):
            raise HTTPException(
                status_code=400,
                detail=f"'{label}' must be a video file. Got: {content_type}"
            )
    data = await file.read()
    size_mb = len(data) / (1024 * 1024)
    if size_mb > MAX_VIDEO_MB:
        raise HTTPException(
            status_code=413,
            detail=f"'{label}' exceeds {MAX_VIDEO_MB}MB limit ({size_mb:.1f}MB uploaded)"
        )
    return data


def _validate_required(**fields: str):
    """
    Raise a clear 422 error if any required string field is empty or whitespace-only.
    Usage: _validate_required(title=title, concept_description=concept_description)
    """
    empty = [name for name, value in fields.items() if not value or not str(value).strip()]
    if empty:
        raise HTTPException(
            status_code=422,
            detail=f"Required field(s) cannot be empty: {', '.join(empty)}",
        )


# ─────────────────────────────────────────────
# HEALTH
# ─────────────────────────────────────────────

@app.get("/health", tags=["System"], summary="Health Check")
def health():
    """Returns API status."""
    return {"status": "ok", "service": "Video Intelligence Testing System", "version": "3.0.0"}


# ─────────────────────────────────────────────
# 1. MOVIE TESTING
# ─────────────────────────────────────────────

@app.post("/test/movie", tags=["Testing"], summary=" Movie / Trailer Testing")
async def test_movie(
    video: UploadFile = File(..., description="Movie trailer or clip (.mp4, .mov, .avi, .mkv, .webm)"),
    title: str = Form(..., description="Movie title", example="Inception 2"),
    genre: Literal["Action", "Drama", "Comedy", "Horror", "Sci-Fi", "Romance", "Thriller", "Documentary"] = Form(..., description="Genre: Action | Drama | Comedy | Horror | Sci-Fi | Romance | Thriller | Documentary", example="Sci-Fi"),
    demographics: Literal["13-17", "18-24", "25-34", "35-44", "45-54", "55+"] = Form(..., description="Target age group: 13-17 | 18-24 | 25-34 | 35-44 | 45-54 | 55+", example="18-24"),
    ott_platform: Literal["Netflix", "Prime", "YouTube", "Disney+", "Hulu", "Apple TV"] = Form(..., description="OTT platform: Netflix | Prime | YouTube | Disney+ | Hulu | Apple TV", example="Netflix"),
    theme: Optional[str] = Form(None, description="Content theme (optional)", example="Mind-bending reality"),
):
    """
    ###  Movie / Trailer Testing
    """
    _validate_required(title=title)
    video_bytes = await _read_video(video, "video")
    features = await run_in_threadpool(
        extract_video_features, video_bytes, video.filename or "video.mp4"
    )

    # Use extracted duration if form didn't provide one explicitly
    duration = features.duration

    try:
        preds = await run_in_threadpool(
            predict_movie,
            genre=genre,
            duration=duration,
            demographics=demographics,
            platform=ott_platform,
            ott_platform=ott_platform,
            theme=theme,
        )
        return {
            "test_type": "movie",
            "title": title,
            "inputs": {
                "genre": genre,
                "demographics": demographics,
                "ott_platform": ott_platform,
                "theme": theme,
            },
            "video_features": features.to_dict(),
            "predictions": preds,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


# ─────────────────────────────────────────────
# 2. AD TESTING
# ─────────────────────────────────────────────

@app.post("/test/ad", tags=["Testing"], summary=" Ad / Marketing Testing")
async def test_ad(
    video: UploadFile = File(..., description="Ad video file (.mp4, .mov, .avi, .webm)"),
    title: str = Form(..., description="Ad / campaign title", example="Nike Summer 2025"),
    category: Literal["Fashion", "Tech", "Food", "Travel", "Health", "Finance", "Gaming"] = Form(..., description="Category", example="Fashion"),
    theme: Literal["Sale", "Emotional", "Humor", "Informational", "Inspirational", "Fear-of-missing-out"] = Form(..., description="Ad theme", example="Inspirational"),
    demographics: Literal["13-17", "18-24", "25-34", "35-44", "45-54", "55+"] = Form(..., description="Target age group", example="18-24"),
    banner_style: Literal["Colorful", "Minimal", "Bold", "Elegant", "Retro", "Modern"] = Form(..., description="Banner style", example="Bold"),
    target_platform: Literal["Instagram", "YouTube", "Facebook", "TikTok", "Twitter", "LinkedIn"] = Form(..., description="Platform", example="Instagram"),
):
    """
    ###  Ad / Marketing Testing

    Upload an ad video and predict its **marketing performance**.

    **CTR is the most critical metric for ads.**

    **Outputs:**
    - `ctr` —   Click-through rate (most important for ads)
    - `expected_views` — Predicted reach
    - `hook_effectiveness` — Opening impact score (0–100)
    - `engagement_rate` — Interaction % (0–100)
    - `retention_rate` — Watch completion % (0–100)
    - `video_features` — Extracted video metadata
    """
    _validate_required(title=title)
    video_bytes = await _read_video(video, "video")
    features = await run_in_threadpool(
        extract_video_features, video_bytes, video.filename or "ad.mp4"
    )

    try:
        preds = await run_in_threadpool(
            predict_ad,
            platform=target_platform,
            theme=theme,
            banner_style=banner_style,
            demographics=demographics,
            category=category,
            duration=features.duration,
        )
        return {
            "test_type": "ad",
            "title": title,
            "inputs": {
                "category": category,
                "theme": theme,
                "demographics": demographics,
                "banner_style": banner_style,
                "target_platform": target_platform,
            },
            "video_features": features.to_dict(),
            "predictions": preds,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


# ─────────────────────────────────────────────
# 3. CONCEPT TESTING  (no video — text only)
# ─────────────────────────────────────────────

@app.post("/test/concept", tags=["Testing"], summary=" Concept / Idea Testing (No Video)")
async def test_concept(
    concept_description: str = Form(
        ...,
        description="Detailed description of your idea. More detail = better prediction.",
        example="An AI-powered fitness app for teenagers that personalizes workout plans using real-time body metrics and gamification to keep them motivated daily.",
        min_length=10,
    ),
    category: Literal["Tech", "Fashion", "Health", "Entertainment", "Finance", "Food", "Education", "Travel"] = Form(..., description="Category", example="Health"),
    theme: Literal["Innovation", "Sustainability", "Luxury", "Affordability", "Community", "Adventure"] = Form(..., description="Theme", example="Innovation"),
    demographics: Optional[Literal["13-17", "18-24", "25-34", "35-44", "45-54", "55+"]] = Form(None, description="Target age group (optional)", example="13-17"),
    target_platform: Optional[Literal["Instagram", "YouTube", "TikTok", "LinkedIn", "Facebook", "Twitter"]] = Form(None, description="Target platform (optional)", example="TikTok"),
):
    """
    ### 💡 Concept / Idea Testing

    **No video needed.** Evaluate your idea before spending on production.

    Submit a text description and get scores for:
    - `acceptance_score` — Will audiences accept this idea? (0–100)
    - `market_fit_score` — Does it fit the market? (0–100)
    - `audience_interest_score` — How interested will your audience be? (0–100)
    - `estimated_views` — Predicted reach if executed well
    """
    _validate_required(concept_description=concept_description)
    try:
        preds = await run_in_threadpool(
            predict_concept,
            category=category,
            theme=theme,
            platform=target_platform or "YouTube",
            demographics=demographics or "18-24",
            concept_description=concept_description,
        )
        return {
            "test_type": "concept",
            "inputs": {
                "category": category,
                "theme": theme,
                "demographics": demographics,
                "target_platform": target_platform,
                "concept_word_count": len(concept_description.split()),
            },
            "predictions": preds,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


# ─────────────────────────────────────────────
# 4. A/B TESTING  (TWO video uploads)
# ─────────────────────────────────────────────

@app.post("/test/ab", tags=["Testing"], summary=" A/B Comparison Testing (2 Videos)")
async def test_ab(
    video_a: UploadFile = File(..., description="Video A — first version to compare"),
    video_b: UploadFile = File(..., description="Video B — second version to compare"),
    category: Literal["Ad", "Movie"] = Form(..., description="Content type: Ad | Movie", example="Ad"),
    secondary_category: str = Form(..., description="Genre (Movie) or product category (Ad): Tech | Fashion | Health | etc.", example="Tech"),
    theme: Literal["Sale", "Emotional", "Humor", "Informational", "Inspirational", "Fear-of-missing-out", "Innovation", "Sustainability", "Luxury", "Affordability", "Community", "Adventure"] = Form(..., description="Theme", example="Emotional"),
    demographics: Literal["13-17", "18-24", "25-34", "35-44", "45-54", "55+"] = Form(..., description="Target age group", example="25-34"),
    target_platform: Literal["Instagram", "YouTube", "Facebook", "TikTok", "Twitter", "LinkedIn", "Netflix", "Prime", "Disney+", "Hulu", "Apple TV"] = Form(..., description="Platform", example="YouTube"),
    # Ad-specific
    banner_style_a: Optional[Literal["Colorful", "Minimal", "Bold", "Elegant", "Retro", "Modern"]] = Form(None, description="[Ad only] Video A banner style", example="Bold"),
    banner_style_b: Optional[Literal["Colorful", "Minimal", "Bold", "Elegant", "Retro", "Modern"]] = Form(None, description="[Ad only] Video B banner style", example="Minimal"),
    # Movie-specific
    genre_a: Optional[Literal["Action", "Drama", "Comedy", "Horror", "Sci-Fi", "Romance", "Thriller", "Documentary"]] = Form(None, description="[Movie only] Video A genre", example="Action"),
    genre_b: Optional[Literal["Action", "Drama", "Comedy", "Horror", "Sci-Fi", "Romance", "Thriller", "Documentary"]] = Form(None, description="[Movie only] Video B genre", example="Drama"),
    ott_platform_a: Optional[Literal["Netflix", "Prime", "YouTube", "Disney+", "Hulu", "Apple TV"]] = Form(None, description="[Movie only] Video A OTT platform", example="Netflix"),
    ott_platform_b: Optional[Literal["Netflix", "Prime", "YouTube", "Disney+", "Hulu", "Apple TV"]] = Form(None, description="[Movie only] Video B OTT platform", example="Netflix"),
):
    """
    ###  A/B Comparison Testing

    Upload **two videos** — the system predicts both and declares a winner.

    **How it works:**
    1. Both videos are independently analyzed
    2. A **composite score** is computed: `(engagement × 0.3) + (retention × 0.3) + (hook × 0.25) + (ctr × 0.15)`
    3. The higher-scoring video is declared the **winner**

    **For Ad category:** provide `banner_style_a` and `banner_style_b`

    **For Movie category:** provide `genre_a`, `genre_b`, `ott_platform_a`, `ott_platform_b`

    **Outputs:**
    - `winner` — "A" or "B"
    - `composite_score` — Weighted performance score for each
    - Full metric breakdown (views, engagement, retention, hook, CTR) for both videos
    - `video_features` — Extracted metadata for both uploaded videos
    """
    bytes_a = await _read_video(video_a, "video_a")
    bytes_b = await _read_video(video_b, "video_b")

    feat_a = await run_in_threadpool(
        extract_video_features, bytes_a, video_a.filename or "video_a.mp4"
    )
    feat_b = await run_in_threadpool(
        extract_video_features, bytes_b, video_b.filename or "video_b.mp4"
    )

    try:
        if category.lower() in ("ad", "advertisement"):
            meta_a = {
                "platform": target_platform,
                "theme": theme,
                "banner_style": banner_style_a or "Colorful",
                "demographics": demographics,
                "category": secondary_category,
                "duration": feat_a.duration,
            }
            meta_b = {
                "platform": target_platform,
                "theme": theme,
                "banner_style": banner_style_b or "Minimal",
                "demographics": demographics,
                "category": secondary_category,
                "duration": feat_b.duration,
            }
        else:
            # Movie
            meta_a = {
                "genre": genre_a or secondary_category,
                "duration": feat_a.duration,
                "demographics": demographics,
                "platform": ott_platform_a or target_platform,
                "ott_platform": ott_platform_a or target_platform,
            }
            meta_b = {
                "genre": genre_b or secondary_category,
                "duration": feat_b.duration,
                "demographics": demographics,
                "platform": ott_platform_b or target_platform,
                "ott_platform": ott_platform_b or target_platform,
            }

        result = await run_in_threadpool(predict_ab, meta_a, meta_b, category=category)

        return {
            "test_type": "ab",
            "category": category,
            "winner": result["winner"],
            "composite_score": {
                "A": result["score_a"],
                "B": result["score_b"],
            },
            "video_features": {
                "A": feat_a.to_dict(),
                "B": feat_b.to_dict(),
            },
            "predictions": {
                "A": result["A"],
                "B": result["B"],
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


# ─────────────────────────────────────────────
# 5. UX TESTING
# ─────────────────────────────────────────────

@app.post("/test/ux", tags=["Testing"], summary="UX / Usability Testing")
async def test_ux(
    video: UploadFile = File(..., description="Screen recording or interaction video (.mp4, .mov, .webm)"),
    platform: Literal["Mobile App", "Web", "Desktop", "Tablet"] = Form(..., description="Platform being tested", example="Mobile App"),
    task_type: Optional[Literal["Onboarding", "Checkout", "Search", "Profile Update", "Navigation"]] = Form(None, description="Task type", example="Onboarding"),
    click_count: Optional[int] = Form(None, description="Number of clicks/taps in the session", example=25),
    scroll_depth: Optional[float] = Form(None, description="How far user scrolled (0–100%)", example=70.0),
    error_rate: Optional[float] = Form(None, description="Error/mistake rate during session (0–100%)", example=5.0),
):
    """
    ###  UX / Usability Testing

    Upload a **screen recording** or interaction video to evaluate user experience.

    Unlike other tests, UX Testing focuses on **user behavior** — not content popularity.

    **Session duration is auto-extracted from the video.**

    **Outputs:**
    - `usability_score` — Overall UX quality (0–100, higher = better)
    - `dropoff_rate` — % of users likely to abandon the task
    - `task_success_rate` — % of users likely to complete the task
    - `video_features` — Duration, resolution, motion intensity from the recording
    """
    video_bytes = await _read_video(video, "video")
    features = await run_in_threadpool(
        extract_video_features, video_bytes, video.filename or "screen_recording.mp4"
    )

    try:
        preds = await run_in_threadpool(
            predict_ux,
            platform=platform,
            task_type=task_type or "Navigation",
            session_duration=features.duration,
            click_count=float(click_count) if click_count is not None else 10.0,
            scroll_depth=float(scroll_depth) if scroll_depth is not None else 50.0,
            error_rate=float(error_rate) if error_rate is not None else 5.0,
        )
        return {
            "test_type": "ux",
            "inputs": {
                "platform": platform,
                "task_type": task_type,
                "click_count": click_count,
                "scroll_depth": scroll_depth,
                "error_rate": error_rate,
            },
            "video_features": features.to_dict(),
            "predictions": preds,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

"""
Pydantic v2 schemas for request validation and Swagger UI documentation.
All models include `.model_config` with `json_schema_extra` for example payloads.
Categorical fields use Literal types to enforce valid option selection.
"""

from typing import Optional, Dict, Any, Literal
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────
# SHARED TYPES
# ─────────────────────────────────────────────

class MetricValue(BaseModel):
    value: float | int = Field(..., description="Predicted numeric value")
    confidence: str = Field(..., description="Confidence level e.g. '78%'")


class VideoMetrics(BaseModel):
    expected_views: MetricValue
    hook_effectiveness: MetricValue
    engagement_rate: MetricValue
    retention_rate: MetricValue
    ctr: MetricValue


class ConceptMetrics(BaseModel):
    acceptance_score: MetricValue
    market_fit_score: MetricValue
    audience_interest_score: MetricValue
    estimated_views: MetricValue


class UXMetrics(BaseModel):
    usability_score: MetricValue
    dropoff_rate: MetricValue
    task_success_rate: MetricValue


# ─────────────────────────────────────────────
# SHARED LITERAL TYPES
# ─────────────────────────────────────────────

GenreType        = Literal["Action", "Drama", "Comedy", "Horror", "Sci-Fi", "Romance", "Thriller", "Documentary"]
OTTPlatformType  = Literal["Netflix", "Prime", "YouTube", "Disney+", "Hulu", "Apple TV"]
DemographicsType = Literal["13-17", "18-24", "25-34", "35-44", "45-54", "55+"]
AdPlatformType   = Literal["Instagram", "YouTube", "Facebook", "TikTok", "Twitter", "LinkedIn"]
AdThemeType      = Literal["Sale", "Emotional", "Humor", "Informational", "Inspirational", "Fear-of-missing-out"]
BannerStyleType  = Literal["Colorful", "Minimal", "Bold", "Elegant", "Retro", "Modern"]
AdCategoryType   = Literal["Fashion", "Tech", "Food", "Travel", "Health", "Finance", "Gaming"]
ConceptCatType   = Literal["Tech", "Fashion", "Health", "Entertainment", "Finance", "Food", "Education", "Travel"]
ConceptThemeType = Literal["Innovation", "Sustainability", "Luxury", "Affordability", "Community", "Adventure"]
UXPlatformType   = Literal["Mobile App", "Web", "Desktop", "Tablet"]
UXTaskType       = Literal["Onboarding", "Checkout", "Search", "Profile Update", "Navigation"]
ABCategoryType   = Literal["Ad", "Movie"]


# ─────────────────────────────────────────────
# HEALTH
# ─────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


# ─────────────────────────────────────────────
# MOVIE TESTING
# ─────────────────────────────────────────────

class MovieTestRequest(BaseModel):
    title: str = Field(..., description="Movie / trailer title", example="Inception 2")
    genre: GenreType = Field(
        ...,
        description="Movie genre: Action | Drama | Comedy | Horror | Sci-Fi | Romance | Thriller | Documentary",
        example="Sci-Fi",
    )
    duration: float = Field(..., description="Video duration in seconds", example=150, gt=0)
    demographics: DemographicsType = Field(
        ...,
        description="Target age group: 13-17 | 18-24 | 25-34 | 35-44 | 45-54 | 55+",
        example="18-24",
    )
    ott_platform: OTTPlatformType = Field(
        ...,
        description="Streaming platform: Netflix | Prime | YouTube | Disney+ | Hulu | Apple TV",
        example="Netflix",
    )
    theme: Optional[str] = Field(None, description="Content theme (optional)", example="Mind-bending reality")

    model_config = {
        "json_schema_extra": { 
            "example": {
                "title": "Inception 2",
                "genre": "Sci-Fi",
                "duration": 150,
                "demographics": "18-24",
                "ott_platform": "Netflix",
                "theme": "Mind-bending reality",
            }
        }
    }


class MovieTestResponse(BaseModel):
    test_type: str
    title: str
    inputs: Dict[str, Any]
    predictions: VideoMetrics


# ─────────────────────────────────────────────
# AD TESTING
# ─────────────────────────────────────────────

class AdTestRequest(BaseModel):
    title: str = Field(..., description="Ad / campaign title", example="Nike Summer 2025")
    category: AdCategoryType = Field(
        ...,
        description="Product category: Fashion | Tech | Food | Travel | Health | Finance | Gaming",
        example="Fashion",
    )
    theme: AdThemeType = Field(
        ...,
        description="Ad theme: Sale | Emotional | Humor | Informational | Inspirational | Fear-of-missing-out",
        example="Inspirational",
    )
    duration: float = Field(..., description="Ad duration in seconds", example=30, gt=0)
    demographics: DemographicsType = Field(
        ...,
        description="Target age group: 13-17 | 18-24 | 25-34 | 35-44 | 45-54 | 55+",
        example="18-24",
    )
    banner_style: BannerStyleType = Field(
        ...,
        description="Visual style: Colorful | Minimal | Bold | Elegant | Retro | Modern",
        example="Bold",
    )
    target_platform: AdPlatformType = Field(
        ...,
        description="Ad platform: Instagram | YouTube | Facebook | TikTok | Twitter | LinkedIn",
        example="Instagram",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "title": "Nike Summer 2025",
                "category": "Fashion",
                "theme": "Inspirational",
                "duration": 30,
                "demographics": "18-24",
                "banner_style": "Bold",
                "target_platform": "Instagram",
            }
        }
    }


class AdTestResponse(BaseModel):
    test_type: str
    title: str
    inputs: Dict[str, Any]
    predictions: VideoMetrics


# ─────────────────────────────────────────────
# CONCEPT TESTING
# ─────────────────────────────────────────────

class ConceptTestRequest(BaseModel):
    concept_description: str = Field(
        ...,
        description="Detailed text description of the concept/idea. More detail = better prediction.",
        example="An AI-powered fitness app for teenagers that personalizes daily workout plans using real-time body metrics and gamification to keep teens motivated and consistent.",
        min_length=10,
    )
    category: ConceptCatType = Field(
        ...,
        description="Concept category: Tech | Fashion | Health | Entertainment | Finance | Food | Education | Travel",
        example="Health",
    )
    theme: ConceptThemeType = Field(
        ...,
        description="Concept theme: Innovation | Sustainability | Luxury | Affordability | Community | Adventure",
        example="Innovation",
    )
    demographics: Optional[DemographicsType] = Field(
        None,
        description="Target audience (optional): 13-17 | 18-24 | 25-34 | 35-44 | 45-54 | 55+",
        example="13-17",
    )
    target_platform: Optional[AdPlatformType] = Field(
        None,
        description="Target platform (optional): Instagram | YouTube | TikTok | LinkedIn | Facebook | Twitter",
        example="TikTok",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "concept_description": "An AI-powered fitness app for teenagers that personalizes daily workout plans using real-time body metrics and gamification to keep teens motivated and consistent.",
                "category": "Health",
                "theme": "Innovation",
                "demographics": "13-17",
                "target_platform": "TikTok",
            }
        }
    }


class ConceptTestResponse(BaseModel):
    test_type: str
    inputs: Dict[str, Any]
    concept_word_count: int
    predictions: ConceptMetrics


# ─────────────────────────────────────────────
# A/B TESTING
# ─────────────────────────────────────────────

class ABTestRequest(BaseModel):
    category: ABCategoryType = Field(
        ...,
        description="Content type: Ad | Movie",
        example="Ad",
    )
    demographics: DemographicsType = Field(
        ...,
        description="Target audience: 13-17 | 18-24 | 25-34 | 35-44 | 45-54 | 55+",
        example="25-34",
    )
    target_platform: Literal[
        "Instagram", "YouTube", "Facebook", "TikTok", "Twitter", "LinkedIn",
        "Netflix", "Prime", "Disney+", "Hulu", "Apple TV"
    ] = Field(..., description="Platform", example="YouTube")
    duration: float = Field(..., description="Video duration in seconds", example=30, gt=0)
    secondary_category: str = Field(
        ...,
        description="Genre (Movie) or product category (Ad)",
        example="Tech",
    )
    theme: Literal[
        "Sale", "Emotional", "Humor", "Informational", "Inspirational", "Fear-of-missing-out",
        "Innovation", "Sustainability", "Luxury", "Affordability", "Community", "Adventure"
    ] = Field(..., description="Content theme", example="Emotional")
    video_a: Dict[str, Any] = Field(
        default_factory=dict,
        description="Video A metadata. For Ad: {banner_style}. For Movie: {genre, ott_platform}.",
        example={"banner_style": "Bold"},
    )
    video_b: Dict[str, Any] = Field(
        default_factory=dict,
        description="Video B metadata. For Ad: {banner_style}. For Movie: {genre, ott_platform}.",
        example={"banner_style": "Minimal"},
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "category": "Ad",
                "demographics": "25-34",
                "target_platform": "YouTube",
                "duration": 30,
                "secondary_category": "Tech",
                "theme": "Emotional",
                "video_a": {"banner_style": "Bold"},
                "video_b": {"banner_style": "Minimal"},
            }
        }
    }


class ABCompositeScore(BaseModel):
    A: float
    B: float


class ABPredictions(BaseModel):
    A: VideoMetrics
    B: VideoMetrics


class ABTestResponse(BaseModel):
    test_type: str
    category: str
    winner: Literal["A", "B"]
    composite_score: ABCompositeScore
    predictions: ABPredictions


# ─────────────────────────────────────────────
# UX TESTING
# ─────────────────────────────────────────────

class UXTestRequest(BaseModel):
    platform: UXPlatformType = Field(
        ...,
        description="Platform being tested: Mobile App | Web | Desktop | Tablet",
        example="Mobile App",
    )
    task_type: Optional[UXTaskType] = Field(
        None,
        description="Type of user task: Onboarding | Checkout | Search | Profile Update | Navigation",
        example="Onboarding",
    )
    session_duration: float = Field(
        ...,
        description="Session duration in seconds",
        example=120,
        gt=0,
    )
    click_count: Optional[int] = Field(None, description="Number of clicks during session", example=25, ge=0)
    scroll_depth: Optional[float] = Field(None, description="How far user scrolled (0–100%)", example=70, ge=0, le=100)
    error_rate: Optional[float] = Field(None, description="Error/mistake rate (0–100%)", example=5, ge=0, le=100)

    model_config = {
        "json_schema_extra": {
            "example": {
                "platform": "Mobile App",
                "task_type": "Onboarding",
                "session_duration": 120,
                "click_count": 25,
                "scroll_depth": 70,
                "error_rate": 5,
            }
        }
    }


class UXTestResponse(BaseModel):
    test_type: str
    inputs: Dict[str, Any]
    predictions: UXMetrics

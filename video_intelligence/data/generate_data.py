"""
Synthetic Data Generator for Video Intelligence Testing System
Generates training data for all 5 testing types.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 2000  # samples per dataset

# ─────────────────────────────────────────────
# 1. MOVIE TESTING DATA
# ─────────────────────────────────────────────
def generate_movie_data():
    genres = ["Action", "Drama", "Comedy", "Horror", "Sci-Fi", "Romance", "Thriller", "Documentary"]
    platforms = ["Netflix", "Prime", "YouTube", "Disney+", "Hulu", "Apple TV"]
    demographics = ["13-17", "18-24", "25-34", "35-44", "45-54", "55+"]

    genre_idx = np.random.randint(0, len(genres), N)
    platform_idx = np.random.randint(0, len(platforms), N)
    demo_idx = np.random.randint(0, len(demographics), N)
    duration = np.random.uniform(30, 300, N)  # seconds

    # Feature engineering
    genre_multiplier = np.array([1.4, 1.0, 1.2, 0.9, 1.3, 0.8, 1.1, 0.7])[genre_idx]
    platform_multiplier = np.array([1.5, 1.3, 1.2, 1.1, 1.0, 0.9])[platform_idx]
    demo_multiplier = np.array([0.8, 1.4, 1.3, 1.1, 0.9, 0.7])[demo_idx]
    duration_factor = np.clip(1 - (duration - 90) / 300, 0.5, 1.2)

    base = genre_multiplier * platform_multiplier * demo_multiplier * duration_factor

    expected_views = np.clip(base * np.random.uniform(50000, 300000, N) + np.random.normal(0, 10000, N), 1000, 1e7).astype(int)
    engagement_rate = np.clip(base * np.random.uniform(40, 90, N) + np.random.normal(0, 5, N), 5, 99)
    retention_rate = np.clip(base * np.random.uniform(40, 85, N) + np.random.normal(0, 5, N), 5, 99)
    hook_effectiveness = np.clip(base * np.random.uniform(35, 85, N) + np.random.normal(0, 6, N), 5, 99)
    ctr = np.clip(base * np.random.uniform(1, 8, N) + np.random.normal(0, 0.5, N), 0.1, 20)

    df = pd.DataFrame({
        "genre": [genres[i] for i in genre_idx],
        "platform": [platforms[i] for i in platform_idx],
        "demographics": [demographics[i] for i in demo_idx],
        "duration": duration.round(1),
        "expected_views": expected_views,
        "engagement_rate": engagement_rate.round(2),
        "retention_rate": retention_rate.round(2),
        "hook_effectiveness": hook_effectiveness.round(2),
        "ctr": ctr.round(2),
    })
    return df


# ─────────────────────────────────────────────
# 2. AD TESTING DATA
# ─────────────────────────────────────────────
def generate_ad_data():
    platforms = ["Instagram", "YouTube", "Facebook", "TikTok", "Twitter", "LinkedIn"]
    themes = ["Sale", "Emotional", "Humor", "Informational", "Inspirational", "Fear-of-missing-out"]
    banner_styles = ["Colorful", "Minimal", "Bold", "Elegant", "Retro", "Modern"]
    demographics = ["13-17", "18-24", "25-34", "35-44", "45-54", "55+"]
    categories = ["Fashion", "Tech", "Food", "Travel", "Health", "Finance", "Gaming"]

    platform_idx = np.random.randint(0, len(platforms), N)
    theme_idx = np.random.randint(0, len(themes), N)
    banner_idx = np.random.randint(0, len(banner_styles), N)
    demo_idx = np.random.randint(0, len(demographics), N)
    cat_idx = np.random.randint(0, len(categories), N)
    duration = np.random.uniform(5, 60, N)

    platform_mult = np.array([1.3, 1.5, 1.1, 1.4, 0.9, 0.8])[platform_idx]
    theme_mult = np.array([1.2, 1.4, 1.3, 1.0, 1.1, 1.25])[theme_idx]
    banner_mult = np.array([1.2, 0.9, 1.3, 1.1, 0.95, 1.15])[banner_idx]
    demo_mult = np.array([0.9, 1.5, 1.4, 1.1, 0.9, 0.7])[demo_idx]
    duration_factor = np.clip(1 - (duration - 15) / 60, 0.6, 1.1)

    base = platform_mult * theme_mult * banner_mult * demo_mult * duration_factor

    expected_views = np.clip(base * np.random.uniform(20000, 500000, N) + np.random.normal(0, 5000, N), 500, 5e6).astype(int)
    engagement_rate = np.clip(base * np.random.uniform(30, 85, N) + np.random.normal(0, 5, N), 1, 99)
    retention_rate = np.clip(base * np.random.uniform(30, 80, N) + np.random.normal(0, 5, N), 1, 99)
    hook_effectiveness = np.clip(base * np.random.uniform(30, 80, N) + np.random.normal(0, 6, N), 1, 99)
    ctr = np.clip(base * np.random.uniform(2, 12, N) + np.random.normal(0, 0.8, N), 0.1, 30)

    df = pd.DataFrame({
        "platform": [platforms[i] for i in platform_idx],
        "theme": [themes[i] for i in theme_idx],
        "banner_style": [banner_styles[i] for i in banner_idx],
        "demographics": [demographics[i] for i in demo_idx],
        "category": [categories[i] for i in cat_idx],
        "duration": duration.round(1),
        "expected_views": expected_views,
        "engagement_rate": engagement_rate.round(2),
        "retention_rate": retention_rate.round(2),
        "hook_effectiveness": hook_effectiveness.round(2),
        "ctr": ctr.round(2),
    })
    return df


# ─────────────────────────────────────────────
# 3. CONCEPT TESTING DATA
# ─────────────────────────────────────────────
def generate_concept_data():
    categories = ["Tech", "Fashion", "Health", "Entertainment", "Finance", "Food", "Education", "Travel"]
    themes = ["Innovation", "Sustainability", "Luxury", "Affordability", "Community", "Adventure"]
    platforms = ["Instagram", "YouTube", "TikTok", "LinkedIn", "Facebook", "Twitter"]
    demographics = ["13-17", "18-24", "25-34", "35-44", "45-54", "55+"]

    cat_idx = np.random.randint(0, len(categories), N)
    theme_idx = np.random.randint(0, len(themes), N)
    platform_idx = np.random.randint(0, len(platforms), N)
    demo_idx = np.random.randint(0, len(demographics), N)
    # concept_length: proxy for richness of description (word count)
    concept_length = np.random.randint(20, 200, N)

    cat_mult = np.array([1.4, 1.1, 1.3, 1.2, 0.9, 1.0, 1.1, 1.15])[cat_idx]
    theme_mult = np.array([1.3, 1.2, 1.1, 1.0, 1.15, 1.25])[theme_idx]
    platform_mult = np.array([1.2, 1.4, 1.35, 0.9, 1.0, 0.95])[platform_idx]
    demo_mult = np.array([0.85, 1.4, 1.35, 1.1, 0.9, 0.75])[demo_idx]
    length_factor = np.clip(concept_length / 100, 0.5, 1.5)

    base = cat_mult * theme_mult * platform_mult * demo_mult * length_factor

    acceptance_score = np.clip(base * np.random.uniform(40, 90, N) + np.random.normal(0, 5, N), 1, 100)
    market_fit_score = np.clip(base * np.random.uniform(35, 90, N) + np.random.normal(0, 5, N), 1, 100)
    audience_interest = np.clip(base * np.random.uniform(35, 90, N) + np.random.normal(0, 5, N), 1, 100)
    estimated_views = np.clip(base * np.random.uniform(10000, 200000, N) + np.random.normal(0, 5000, N), 100, 2e6).astype(int)

    df = pd.DataFrame({
        "category": [categories[i] for i in cat_idx],
        "theme": [themes[i] for i in theme_idx],
        "platform": [platforms[i] for i in platform_idx],
        "demographics": [demographics[i] for i in demo_idx],
        "concept_length": concept_length,
        "acceptance_score": acceptance_score.round(2),
        "market_fit_score": market_fit_score.round(2),
        "audience_interest_score": audience_interest.round(2),
        "estimated_views": estimated_views,
    })
    return df


# ─────────────────────────────────────────────
# 4. UX TESTING DATA
# ─────────────────────────────────────────────
def generate_ux_data():
    platforms = ["Mobile App", "Web", "Desktop", "Tablet"]
    task_types = ["Onboarding", "Checkout", "Search", "Profile Update", "Navigation"]

    platform_idx = np.random.randint(0, len(platforms), N)
    task_idx = np.random.randint(0, len(task_types), N)
    session_duration = np.random.uniform(10, 600, N)  # seconds
    click_count = np.random.randint(1, 80, N)
    scroll_depth = np.random.uniform(0, 100, N)  # percentage
    error_rate = np.random.uniform(0, 30, N)  # percentage

    platform_mult = np.array([1.2, 1.0, 1.1, 1.05])[platform_idx]
    task_mult = np.array([0.8, 0.9, 1.1, 1.0, 1.05])[task_idx]
    session_factor = np.clip(np.log1p(session_duration) / 6, 0.3, 1.5)
    error_penalty = np.clip(1 - error_rate / 40, 0.4, 1.0)

    base = platform_mult * task_mult * session_factor * error_penalty

    usability_score = np.clip(base * np.random.uniform(40, 95, N) + np.random.normal(0, 5, N), 1, 100)
    dropoff_rate = np.clip((1 / base) * np.random.uniform(5, 50, N) + np.random.normal(0, 3, N), 0, 100)
    task_success_rate = np.clip(base * np.random.uniform(40, 95, N) + np.random.normal(0, 5, N), 0, 100)

    df = pd.DataFrame({
        "platform": [platforms[i] for i in platform_idx],
        "task_type": [task_types[i] for i in task_idx],
        "session_duration": session_duration.round(1),
        "click_count": click_count,
        "scroll_depth": scroll_depth.round(2),
        "error_rate": error_rate.round(2),
        "usability_score": usability_score.round(2),
        "dropoff_rate": dropoff_rate.round(2),
        "task_success_rate": task_success_rate.round(2),
    })
    return df


if __name__ == "__main__":
    os.makedirs("data/csv", exist_ok=True)
    generate_movie_data().to_csv("data/csv/movie_data.csv", index=False)
    generate_ad_data().to_csv("data/csv/ad_data.csv", index=False)
    generate_concept_data().to_csv("data/csv/concept_data.csv", index=False)
    generate_ux_data().to_csv("data/csv/ux_data.csv", index=False)
    print("✅ All datasets generated!")

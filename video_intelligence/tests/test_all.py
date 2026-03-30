"""
Quick test script to validate all 5 predictors work correctly.
Run AFTER setup.py: python tests/test_all.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.predictor import predict_movie, predict_ad, predict_concept, predict_ab, predict_ux
import json

def pretty(title, result):
    print(f"\n{'='*55}")
    print(f"  {title}")
    print('='*55)
    print(json.dumps(result, indent=2))

# 1. Movie
pretty(" MOVIE TEST", predict_movie(
    genre="Action",
    duration=120,
    demographics="18-24",
    platform="Netflix",
    ott_platform="Netflix"
))

# 2. Ad
pretty(" AD TEST", predict_ad(
    platform="Instagram",
    theme="Emotional",
    banner_style="Bold",
    demographics="25-34",
    category="Tech",
    duration=30
))

# 3. Concept
pretty(" CONCEPT TEST", predict_concept(
    category="Tech",
    theme="Innovation",
    platform="YouTube",
    demographics="18-24",
    concept_description="An AI-powered fitness app for teenagers that personalizes workout plans using real-time body metrics and gamification to keep them motivated daily."
))

# 4. A/B
pretty(" A/B TEST", predict_ab(
    video_a_meta={"platform": "Instagram", "theme": "Emotional", "banner_style": "Bold", "demographics": "18-24", "category": "Tech", "duration": 30},
    video_b_meta={"platform": "Instagram", "theme": "Emotional", "banner_style": "Minimal", "demographics": "18-24", "category": "Tech", "duration": 30},
    category="Ad"
))

# 5. UX
pretty(" UX TEST", predict_ux(
    platform="Mobile App",
    task_type="Onboarding",
    session_duration=120,
    click_count=25,
    scroll_depth=70,
    error_rate=5
))

print("\n All tests passed!")

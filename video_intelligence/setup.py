#!/usr/bin/env python3
"""
One-time setup: generates data and trains all ML models.
Run this BEFORE starting the FastAPI server.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

print("=" * 60)
print("  Video Intelligence Testing System — Setup")
print("=" * 60)

from models.train_models import (
    train_movie_model,
    train_ad_model,
    train_concept_model,
    train_ux_model,
)

train_movie_model()
train_ad_model()
train_concept_model()
train_ux_model()

print("\n" + "=" * 60)
print("✅ Setup complete! You can now run: uvicorn video_intelligence.main:app --reload")
print("=" * 60)

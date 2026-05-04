# 🎬 Video Intelligence Testing System — FastAPI

AI-powered REST API to evaluate and predict video content performance across **5 testing types**, with built-in **Swagger UI**.

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train all ML models (one-time setup)
python video_intelligence/setup.py

# 3. Start the API server
uvicorn video_intelligence.main:app --reload

# 4. Open Swagger UI in browser
# 👉 http://localhost:8000/docs
# 👉 http://localhost:8000/redoc
```

---

## 📁 Project Structure

```
video_intelligence/
├── main.py                 ← FastAPI entrypoint ⭐
├── schemas.py              ← Pydantic request/response models
├── setup.py                ← Train all ML models (run once)
├── requirements.txt
├── data/
│   └── generate_data.py    ← Synthetic training data
├── models/
│   ├── train_models.py     ← ML training scripts
│   └── *.pkl               ← Saved trained models (included)
├── utils/
│   └── predictor.py        ← Model inference logic
└── tests/
    └── test_all.py         ← Validate all 5 predictors
```

---

## 📡 Endpoints

| Method | URL | Description |
|--------|-----|-------------|
| GET | `/docs` |  Swagger UI |
| GET | `/redoc` |  ReDoc UI |
| GET | `/health` | Health check |
| POST | `/test/movie` |  Movie/trailer testing |
| POST | `/test/ad` |  Ad testing |
| POST | `/test/concept` |  Concept testing |
| POST | `/test/ab` |  A/B testing |
| POST | `/test/ux` |  UX testing |

---

##  Response Format

```json
{
  "test_type": "movie",
  "title": "Inception 2",
  "predictions": {
    "expected_views":     { "value": 245000, "confidence": "73%" },
    "hook_effectiveness": { "value": 67.4,   "confidence": "79%" },
    "engagement_rate":    { "value": 72.1,   "confidence": "81%" },
    "retention_rate":     { "value": 68.5,   "confidence": "83%" },
    "ctr":                { "value": 4.8,    "confidence": "71%" }
  }
}
```

---

##  Valid Field Values

| Field | Options |
|-------|---------|
| `genre` | Action, Drama, Comedy, Horror, Sci-Fi, Romance, Thriller, Documentary |
| `ott_platform` | Netflix, Prime, YouTube, Disney+, Hulu, Apple TV |
| `target_platform` | Instagram, YouTube, Facebook, TikTok, Twitter, LinkedIn |
| `banner_style` | Colorful, Minimal, Bold, Elegant, Retro, Modern |
| `theme` | Sale, Emotional, Humor, Informational, Inspirational, Fear-of-missing-out |
| `demographics` | 13-17, 18-24, 25-34, 35-44, 45-54, 55+ |
| `platform` (UX) | Mobile App, Web, Desktop, Tablet |
| `task_type` | Onboarding, Checkout, Search, Profile Update, Navigation |

# 🎬 Video Intelligence API

A FastAPI-based machine learning system that predicts video performance metrics using real YouTube data.

Upload a video and get instant predictions for:
- **Expected Views**
- **Engagement Rate**
- **Retention Rate**
- **Hook Effectiveness**
- **Click-Through Rate (CTR)**

Supports testing types: **Movie**, **Ad**, **Concept**, **UX**, and **A/B Testing**.

---


### 2. Create & activate virtual environment

```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

Real YouTube data is already included in `data/csv/movie_real_data.csv`.
Just run the trainer to generate the model files:

```bash
python video_intelligence/train_movie_real.py
```

This creates the `.pkl` model files in the `models/` folder.

### 5. Start the API

```bash
uvicorn video_intelligence.main:app --reload
```

Visit **http://127.0.0.1:8000/docs** for the interactive Swagger UI.

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/test/movie` | Predict movie trailer performance |
| `POST` | `/test/ad` | Predict ad performance |
| `POST` | `/test/concept` | Test a video concept |
| `POST` | `/test/ux` | UX/usability testing |
| `POST` | `/test/ab` | A/B comparison between two videos |
| `GET`  | `/health` | API health check |

---

## 🎯 Example Request (Movie)

```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/test/movie' \
  -H 'accept: application/json' \
  -H 'Content-Type: multipart/form-data' \
  -F 'video=@your_video.mp4;type=video/mp4' \
  -F 'title=My Movie Title' \
  -F 'genre=Action' \
  -F 'demographics=18-24' \
  -F 'ott_platform=Netflix' \
  -F 'theme=Survival'
```

### Example Response

```json
{
  "expected_views":     { "value": 4200000,  "confidence": "72%" },
  "engagement_rate":    { "value": 6.8,      "confidence": "81%" },
  "retention_rate":     { "value": 52.3,     "confidence": "79%" },
  "hook_effectiveness": { "value": 61.4,     "confidence": "77%" },
  "ctr":                { "value": 4.2,      "confidence": "74%" }
}
```

---

## 📁 Project Structure

```
video_intelligence/
├── main.py                     # FastAPI app entry point
├── schemas.py                  # Pydantic request/response models
├── requirements.txt            # Python dependencies
├── train_movie_real.py         # Model training script
├── collect_youtube_data.py     # YouTube data collector (needs API key)
│
├── data/
│   └── csv/
│       └── movie_real_data.csv # Real YouTube trailer data (included)
│
├── models/                     # Auto-generated after training (git-ignored)
│   ├── movie_model.pkl
│   ├── movie_encoders.pkl
│   └── ...
│
├── routes/                     # API route handlers
├── utils/
│   └── predictor.py            # ML inference logic
└── tests/                      # Test suite
```

---

## 📊 Collecting More Data (Optional)

To collect fresh YouTube data and improve the model:

```bash
python collect_youtube_data.py --key YOUR_YOUTUBE_API_KEY --rows 1000
```

> Data is **appended** to the existing CSV — not overwritten. More data = better model!

Then retrain:

```bash
python video_intelligence/train_movie_real.py
```

---

## 🛠️ Requirements

- Python 3.9+
- YouTube Data API v3 key *(only needed for data collection)*
- See `requirements.txt` for full package list

## 📄 License

MIT License — free to use, modify, and distribute.

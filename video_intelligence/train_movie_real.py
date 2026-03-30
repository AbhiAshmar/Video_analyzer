
import os, sys, pickle
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# ── Bulletproof path finder ───────────────────────────────────
_THIS_FILE = os.path.abspath(__file__)
_THIS_DIR  = os.path.dirname(_THIS_FILE)

def _find_csv():
    candidates = [
        os.path.join(_THIS_DIR, "data", "csv", "movie_real_data.csv"),
        os.path.join(_THIS_DIR, "..", "data", "csv", "movie_real_data.csv"),
        os.path.join(os.getcwd(), "data", "csv", "movie_real_data.csv"),
    ]
    for p in candidates:
        p = os.path.normpath(os.path.abspath(p))
        if os.path.exists(p):
            return p
    return os.path.normpath(candidates[0])

def _find_models_dir():
    for p in [os.path.join(_THIS_DIR, "models"), os.path.join(_THIS_DIR, "..", "models")]:
        p = os.path.normpath(os.path.abspath(p))
        if os.path.isdir(p):
            return p
    return _THIS_DIR

REAL_DATA_PATH = _find_csv()
MODEL_DIR      = _find_models_dir()

# ── Column definitions ────────────────────────────────────────
CAT_COLS     = ["genre", "theme", "demographics", "ott_platform"]
FEATURE_COLS = [
    "duration",        # strongest predictable input
    "genre",
    "theme",
    "demographics",
    "ott_platform",
    "subs_log",        # channel size → biggest predictor of views
    "likes_log",       # social proof signal
    "comments_log",    # strongest engagement signal in data
]
TARGET_COLS = [
    "expected_views_log",  # log scale — less noisy than raw
    "engagement_rate",
    "hook_effectiveness",
    "retention_rate",
    "ctr",
]


def save_pkl(name, obj):
    path = os.path.join(MODEL_DIR, f"{name}.pkl")
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"    Saved  {name}.pkl")


# ─────────────────────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────────────────────

def load_data():
    path = os.path.normpath(os.path.abspath(REAL_DATA_PATH))
    print(f"  Looking for CSV at:\n  {path}\n")

    if not os.path.exists(path):
        print("   FILE NOT FOUND.")
        print(f"  Put movie_real_data.csv here:\n  {path}")
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    required = ["duration","genre","theme","demographics","ott_platform",
                "expected_views","engagement_rate","hook_effectiveness",
                "retention_rate","ctr"]
    df = df.dropna(subset=required)
    print(f"    Loaded {len(df)} rows")
    print(f"  Columns: {list(df.columns)}")
    return df


# ─────────────────────────────────────────────────────────────
# FEATURE ENGINEERING — extract every signal available
# ─────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame):
    df = df.copy()

    # 1. Log-scale channel subscribers (fills 1142 nulls with median)
    if "channel_subs" in df.columns:
        median_subs = df["channel_subs"].median()
        df["channel_subs"] = df["channel_subs"].fillna(median_subs)
        df["subs_log"] = np.log1p(df["channel_subs"])
        n_filled = df["channel_subs"].isna().sum()
        print(f"    subs_log: range {df['subs_log'].min():.1f}–{df['subs_log'].max():.1f}  (filled {n_filled} nulls with median)")
    else:
        df["subs_log"] = 10.0   # ~22K subs default
        print("    subs_log: column missing — using default")

    # 2. Log-scale likes (corr=0.267 with views — strong signal)
    if "raw_likes" in df.columns:
        df["likes_log"] = np.log1p(df["raw_likes"].fillna(0))
        print(f"    likes_log: range {df['likes_log'].min():.1f}–{df['likes_log'].max():.1f}")
    else:
        df["likes_log"] = 0.0
        print("    likes_log: raw_likes missing — using 0")

    # 3. Log-scale comments (corr=0.325 with views — STRONGEST unused signal)
    if "raw_comments" in df.columns:
        df["comments_log"] = np.log1p(df["raw_comments"].fillna(0))
        print(f"    comments_log: range {df['comments_log'].min():.1f}–{df['comments_log'].max():.1f}")
    else:
        df["comments_log"] = 0.0
        print("    comments_log: raw_comments missing — using 0")

    return df


# ─────────────────────────────────────────────────────────────
# TARGET ENGINEERING — clean and normalize outputs
# ─────────────────────────────────────────────────────────────

def engineer_targets(df: pd.DataFrame):
    df = df.copy()
    median_views = df["expected_views"].median()

    # expected_views → log scale (reduces noise from 5K–1B range)
    df["expected_views_log"] = np.log1p(df["expected_views"])

    # engagement_rate → scale 0-8% real YouTube to 0-100
    df["engagement_rate"] = np.clip(df["engagement_rate"] * 12, 0, 100)

    # hook_effectiveness + retention_rate → already 0-100
    df["hook_effectiveness"] = np.clip(df["hook_effectiveness"], 0, 100)
    df["retention_rate"]     = np.clip(df["retention_rate"], 0, 100)

    # CTR → recalculate from channel_subs (fix the 75% cap problem)
    if "channel_subs" in df.columns and df["channel_subs"].sum() > 0:
        has_subs = df["channel_subs"] > 0
        df.loc[has_subs, "ctr"] = np.clip(
            df.loc[has_subs, "expected_views"] / df.loc[has_subs, "channel_subs"] * 100,
            0.1, 20.0
        )
        df.loc[~has_subs, "ctr"] = np.clip(
            df.loc[~has_subs, "expected_views"] / median_views * 10,
            0.1, 20.0
        )
    else:
        df["ctr"] = np.clip(df["expected_views"] / median_views * 10, 0.1, 20.0)

    varied_ctr = (df["ctr"] < 20.0).mean() * 100
    print(f"    CTR varied: {varied_ctr:.1f}% of rows have non-capped values")

    return df


# ─────────────────────────────────────────────────────────────
# CLEAN — remove outliers that poison the model
# ─────────────────────────────────────────────────────────────

def clean_data(df: pd.DataFrame):
    before = len(df)

    # Remove top 1% viral outliers (celebrity/mega-budget effect)
    # These are not learnable from genre/duration alone
    threshold = df["expected_views"].quantile(0.99)
    df = df[df["expected_views"] <= threshold]

    # Keep only real trailer lengths (30s–4min)
    df = df[(df["duration"] >= 30) & (df["duration"] <= 240)]

    after = len(df)
    print(f"    Cleaned: {before} → {after} rows  "
          f"(view cap: {threshold:,.0f}, duration: 30–240s)")
    return df


# ─────────────────────────────────────────────────────────────
# BALANCE — oversample rare genres
# ─────────────────────────────────────────────────────────────

def balance_genres(df: pd.DataFrame, min_count: int = 80):
    parts = [df]
    counts = df["genre"].value_counts()
    print("    Genre counts:")
    for genre, count in counts.items():
        bar = "█" * min(int(count / len(df) * 30), 30)
        status = ""
        if count < min_count:
            needed = min_count - count
            rows   = df[df["genre"] == genre]
            extra  = rows.sample(n=needed, replace=True, random_state=42).copy()
            extra["duration"] = (extra["duration"] + np.random.normal(0, 4, len(extra))).clip(30, 240)
            parts.append(extra)
            status = f"→ oversampled to {min_count}"
        print(f"      {genre:15s}  {count:>5}  {bar}  {status}")
    result = pd.concat(parts, ignore_index=True)
    print(f"    Total after balancing: {len(result)}")
    return result


# ─────────────────────────────────────────────────────────────
# ENCODE categoricals
# ─────────────────────────────────────────────────────────────

def encode(df, fit=True, encoders=None):
    df = df.copy()
    if encoders is None:
        encoders = {}
    for col in CAT_COLS:
        if col not in df.columns:
            continue
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            df[col] = df[col].astype(str).apply(
                lambda x: int(le.transform([x])[0]) if x in le.classes_ else -1
            )
    return df, encoders


# ─────────────────────────────────────────────────────────────
# TRAIN
# ─────────────────────────────────────────────────────────────

def train():
    np.random.seed(42)
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("\n" + "="*60)
    print("  Movie Model Trainer — Maximum Accuracy Version")
    print("="*60)

    # 1. Load
    df = load_data()

    # 2. Feature engineering
    print("\n  ── Feature engineering ──")
    df = engineer_features(df)

    # 3. Target engineering
    print("\n  ── Target engineering ──")
    df = engineer_targets(df)

    # 4. Clean
    print("\n  ── Cleaning ──")
    df = clean_data(df)

    # 5. Balance
    print("\n  ── Balancing genres ──")
    df = balance_genres(df, min_count=80)

    # 6. Encode
    df, encoders = encode(df, fit=True)

    # 7. Build X and y
    available_features = [f for f in FEATURE_COLS if f in df.columns]
    print(f"\n  Features used: {available_features}")

    X = df[available_features].values.astype(float)
    y = df[TARGET_COLS].values.astype(float)

    # Safety: replace NaN/Inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  Train: {len(X_train)}   Test: {len(X_test)}")

    # 8. Train
    print("\n  Training GradientBoosting (500 trees, lr=0.02)...")
    model = MultiOutputRegressor(
        GradientBoostingRegressor(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.02,
            subsample=0.8,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=42,
        ),
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    print("  Done.\n")

    # 9. Evaluate
    y_pred = model.predict(X_test)

    print(f"  {'─'*62}")
    print(f"    Final Results")
    print(f"  {'─'*62}")
    print(f"  {'Output':28s}  {'MAE':>12}  {'R²':>8}  Quality")
    print(f"  {'─'*62}")

    # expected_views — report in real scale, R² in log scale
    real_mae = mean_absolute_error(
        np.expm1(y_test[:, 0]), np.expm1(y_pred[:, 0])
    )
    log_r2 = r2_score(y_test[:, 0], y_pred[:, 0])
    q = " Good" if log_r2 > 0.5 else "  Moderate" if log_r2 > 0.3 else " Poor (views are noisy)"
    print(f"  {'expected_views':28s}  {real_mae:>12,.0f}  {log_r2:>8.3f}  {q}")

    display_names = ["engagement_rate", "hook_effectiveness", "retention_rate", "ctr"]
    for i, col in enumerate(display_names, start=1):
        mae = mean_absolute_error(y_test[:, i], y_pred[:, i])
        r2  = r2_score(y_test[:, i], y_pred[:, i])
        q   = " /Excellent" if r2>0.7 else " Good" if r2>0.5 else "  Moderate" if r2>0.3 else "❌ Poor"
        print(f"  {col:28s}  {mae:>12.3f}  {r2:>8.3f}  {q}")

    print(f"  {'─'*62}")
    print(f"\n  Note: expected_views R² < 0.5 is EXPECTED — views depend on")
    print(f"  marketing budget and star power which are not in your inputs.")
    print(f"  engagement, hook, retention are more controllable and learnable.")

    # 10. Save
    print(f"\n  Saving .pkl files to: {MODEL_DIR}")
    save_pkl("movie_model",       model)
    save_pkl("movie_encoders",    encoders)
    save_pkl("movie_features",    available_features)
    save_pkl("movie_targets",     TARGET_COLS)
    save_pkl("movie_log_targets", ["expected_views"])

    # Clean up old files
    for old in ["movie_view_tiers.pkl","movie_tier_model.pkl","movie_scaler.pkl","movie_has_subs.pkl"]:
        p = os.path.join(MODEL_DIR, old)
        if os.path.exists(p):
            os.remove(p)
            print(f"    Removed old file: {old}")

    print(f"\n{'='*60}")
    print(f"    Training complete on REAL YouTube data!")
    print(f"  Start API:  uvicorn main:app --reload")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    train()
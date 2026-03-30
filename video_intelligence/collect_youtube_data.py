"""
YouTube Movie Trailer Data Collector — All 7 Inputs Version
=============================================================
Collects real trailer data mapped exactly to your 7 model inputs:
  1. title
  2. duration
  3. genre  (secondary_category)
  4. theme
  5. demographics
  6. ott_platform

(Video file is not stored — only its metadata is extracted at inference time)

Output CSV columns match EXACTLY what your model needs:
  INPUTS  → title, duration, genre, theme, demographics, ott_platform
  OUTPUTS → expected_views, engagement_rate, retention_rate, hook_effectiveness, ctr

Install:
    pip install google-api-python-client pandas

Run:
    python collect_youtube_data.py --key YOUR_API_KEY --rows 500
"""

import argparse
import os
import re
import time
import pandas as pd
from googleapiclient.discovery import build


# ──────────────────────────────────────────────────────────────
# FIELD 3 — GENRE (Secondary Category)
# ──────────────────────────────────────────────────────────────
GENRE_MAP = {
    "Action":       ["action", "fight", "war", "battle", "explosion", "superhero", "marvel", "dc comics", "spy", "military"],
    "Horror":       ["horror", "scary", "fear", "terror", "haunted", "ghost", "demon", "slasher", "paranormal", "sinister"],
    "Comedy":       ["comedy", "funny", "laugh", "humor", "hilarious", "comic", "parody", "spoof"],
    "Drama":        ["drama", "emotional", "powerful", "moving", "oscar", "award", "family drama"],
    "Sci-Fi":       ["sci-fi", "science fiction", "space", "future", "alien", "robot", "dystopia", "time travel"],
    "Romance":      ["romance", "romantic", "love story", "relationship", "wedding", "falling in love"],
    "Thriller":     ["thriller", "suspense", "mystery", "crime", "detective", "psychological", "kidnap", "twist"],
    "Documentary":  ["documentary", "real story", "based on true", "docu", "biography", "biopic"],
    "Animation":    ["animated", "animation", "pixar", "dreamworks", "cartoon"],
    "Adventure":    ["adventure", "journey", "quest", "explore", "treasure"],
}

# ──────────────────────────────────────────────────────────────
# FIELD 4 — THEME
# ──────────────────────────────────────────────────────────────
THEME_MAP = {
    "Revenge":       ["revenge", "vengeance", "payback", "retribution"],
    "Survival":      ["survival", "survive", "escape", "rescue", "stranded"],
    "Love":          ["love", "romance", "heart", "relationship", "together"],
    "War":           ["war", "battle", "soldier", "military", "combat", "wwii"],
    "Justice":       ["justice", "law", "court", "innocent", "corrupt", "truth"],
    "Family":        ["family", "father", "mother", "son", "daughter", "home"],
    "Identity":      ["identity", "who am i", "past", "secret"],
    "Power":         ["power", "empire", "king", "throne", "rule", "control"],
    "Friendship":    ["friendship", "friends", "together", "bond", "loyalty"],
    "Redemption":    ["redemption", "second chance", "forgive", "past mistakes"],
    "Good vs Evil":  ["evil", "dark", "villain", "hero", "save the world"],
    "Coming of Age": ["growing up", "teen", "youth", "first time", "school", "college"],
}

# ──────────────────────────────────────────────────────────────
# FIELD 5 — TARGET DEMOGRAPHICS
# ──────────────────────────────────────────────────────────────
GENRE_TO_DEMO = {
    "Action":       "18-24",
    "Horror":       "18-24",
    "Comedy":       "25-34",
    "Drama":        "25-34",
    "Sci-Fi":       "18-24",
    "Romance":      "25-34",
    "Thriller":     "25-34",
    "Documentary":  "35-44",
    "Animation":    "13-17",
    "Adventure":    "13-17",
}
DEMO_KEYWORDS = {
    "13-17": ["kids", "children", "teen", "young adult", "school", "family film"],
    "18-24": ["college", "university", "young", "youth"],
    "25-34": ["adult", "professional", "working"],
    "35-44": ["mature", "mid-life"],
    "45-54": ["classic", "nostalgic", "retro"],
    "55+":   ["senior", "elderly"],
}

# ──────────────────────────────────────────────────────────────
# FIELD 6 — OTT PLATFORM
# ──────────────────────────────────────────────────────────────
PLATFORM_MAP = {
    "Netflix":   ["netflix", "netflix original", "netflix film", "netflix movie"],
    "Prime":     ["prime video", "amazon prime", "amazon studios", "amazon original"],
    "Disney+":   ["disney", "disney plus", "marvel studios", "pixar", "lucasfilm"],
    "Hulu":      ["hulu", "hulu original"],
    "Apple TV":  ["apple tv", "apple original", "apple studios"],
}


def detect_genre(title: str, description: str) -> str:
    text = (title + " " + description).lower()
    for genre, keywords in GENRE_MAP.items():
        if any(k in text for k in keywords):
            return genre
    return "Drama"


def detect_theme(title: str, description: str) -> str:
    text = (title + " " + description).lower()
    for theme, keywords in THEME_MAP.items():
        if any(k in text for k in keywords):
            return theme
    return "Good vs Evil"


def detect_demographics(title: str, description: str, genre: str) -> str:
    text = (title + " " + description).lower()
    for demo, keywords in DEMO_KEYWORDS.items():
        if any(k in text for k in keywords):
            return demo
    return GENRE_TO_DEMO.get(genre, "18-24")


def detect_platform(channel_name: str, title: str, description: str) -> str:
    text = (channel_name + " " + title + " " + description).lower()
    for platform, keywords in PLATFORM_MAP.items():
        if any(k in text for k in keywords):
            return platform
    return "YouTube"


def parse_duration(iso: str) -> float:
    m = re.match(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso)
    if not m:
        return 0.0
    return float(int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + int(m.group(3) or 0))


def calc_engagement_rate(views, likes, comments) -> float:
    if views == 0:
        return 0.0
    return round((likes + comments) / views * 100, 2)


def calc_hook_effectiveness(views, duration, likes) -> float:
    if views == 0 or duration == 0:
        return 0.0
    like_rate   = likes / views
    short_bonus = max(0, 1 - (duration - 90) / 200)
    return round(min(like_rate * 5000 * short_bonus, 100.0), 2)


def calc_retention_rate(views, likes, comments) -> float:
    if views == 0:
        return 0.0
    return round(min((likes + comments) / views * 2000, 100.0), 2)


def calc_ctr(views, subs) -> float:
    if subs == 0:
        return 0.0
    return round(min(views / subs * 100, 20.0), 2)


SEARCH_QUERIES = [
    "Netflix official movie trailer 2024",
    "Prime Video official movie trailer 2024",
    "Disney Plus movie trailer 2024",
    "Apple TV official trailer 2024",
    "action movie official trailer 2024",
    "horror movie official trailer 2024",
    "comedy movie official trailer 2024",
    "drama movie official trailer 2024",
    "sci fi movie official trailer 2024",
    "romance movie official trailer 2024",
    "thriller movie official trailer 2024",
    "documentary official trailer 2024",
    "animation movie trailer 2024",
    "adventure movie trailer 2024",
    "Netflix official movie trailer 2023",
    "Prime Video official movie trailer 2023",
    "blockbuster movie trailer 2023",
    "Bollywood movie trailer 2024 official",
]


def collect(api_key: str, target: int = 500) -> pd.DataFrame:
    yt   = build("youtube", "v3", developerKey=api_key)
    rows = []
    seen = set()

    for query in SEARCH_QUERIES:
        if len(rows) >= target:
            break

        print(f"\n🔍  Searching: {query}")
        page_token = None

        for _ in range(5):
            if len(rows) >= target:
                break

            search = yt.search().list(
                q=query, part="id,snippet", type="video",
                videoDuration="short", maxResults=50,
                pageToken=page_token,
            ).execute()

            ids = [i["id"]["videoId"] for i in search.get("items", []) if i["id"]["videoId"] not in seen]
            if not ids:
                break
            seen.update(ids)

            vids = yt.videos().list(
                part="statistics,contentDetails,snippet",
                id=",".join(ids),
            ).execute()

            ch_ids = list({v["snippet"]["channelId"] for v in vids.get("items", [])})
            channels = yt.channels().list(part="statistics,snippet", id=",".join(ch_ids)).execute()
            ch_data = {
                c["id"]: {
                    "subs": int(c["statistics"].get("subscriberCount", 0)),
                    "name": c["snippet"].get("title", ""),
                }
                for c in channels.get("items", [])
            }

            for v in vids.get("items", []):
                stats   = v.get("statistics", {})
                snippet = v.get("snippet", {})
                details = v.get("contentDetails", {})

                views    = int(stats.get("viewCount",    0))
                likes    = int(stats.get("likeCount",    0))
                comments = int(stats.get("commentCount", 0))
                duration = parse_duration(details.get("duration", "PT0S"))
                ch_id    = snippet.get("channelId", "")
                ch_name  = ch_data.get(ch_id, {}).get("name", "")
                subs     = ch_data.get(ch_id, {}).get("subs", 0)
                title    = snippet.get("title", "")
                desc     = snippet.get("description", "")[:800]

                if views < 5000 or duration < 30 or duration > 600:
                    continue

                # ── All 7 input fields ──
                genre        = detect_genre(title, desc)
                theme        = detect_theme(title, desc)
                demographics = detect_demographics(title, desc, genre)
                ott_platform = detect_platform(ch_name, title, desc)

                # ── All 5 output targets ──
                rows.append({
                    "title":              title,
                    "duration":           round(duration, 1),
                    "genre":              genre,
                    "theme":              theme,
                    "demographics":       demographics,
                    "ott_platform":       ott_platform,
                    "expected_views":     views,
                    "engagement_rate":    calc_engagement_rate(views, likes, comments),
                    "hook_effectiveness": calc_hook_effectiveness(views, duration, likes),
                    "retention_rate":     calc_retention_rate(views, likes, comments),
                    "ctr":                calc_ctr(views, subs),
                    "youtube_id":         v["id"],
                    "channel_name":       ch_name,
                })

                print(f"  [{len(rows):>4}] {genre:12s} | {ott_platform:8s} | {demographics} | {duration:.0f}s | {views:>10,} views | {title[:40]}")

            page_token = search.get("nextPageToken")
            if not page_token:
                break
            time.sleep(0.3)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key",  required=True, help="YouTube Data API v3 key")
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--out",  default="data/csv/movie_real_data.csv")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Movie Training Data Collector")
    print(f"  Target: {args.rows} rows")
    print(f"{'='*60}")

    df = collect(api_key=args.key, target=args.rows)

    if df.empty:
        print("\n No data. Check your API key.")
        return

    # ── Append to existing CSV instead of overwriting ──
    if os.path.exists(args.out):
        existing = pd.read_csv(args.out)
        old_count = len(existing)
        combined = pd.concat([existing, df], ignore_index=True)
        combined.drop_duplicates(subset=["youtube_id"], keep="first", inplace=True)
        new_added = len(combined) - old_count
        combined.to_csv(args.out, index=False)
        df = combined
        print(f"\n{'='*60}")
        print(f" Appended {new_added} new rows  (was {old_count} → now {len(df)}) → {args.out}")
    else:
        df.to_csv(args.out, index=False)
        print(f"\n{'='*60}")
        print(f"  Saved {len(df)} rows → {args.out}")

    print(f"\n  Genre breakdown:    \n{df['genre'].value_counts().to_string()}")
    print(f"\n  Theme breakdown:    \n{df['theme'].value_counts().to_string()}")
    print(f"\n  Demographics:       \n{df['demographics'].value_counts().to_string()}")
    print(f"\n  OTT Platform:       \n{df['ott_platform'].value_counts().to_string()}")
    print(f"\n  Output ranges:")
    for col in ["expected_views", "engagement_rate", "hook_effectiveness", "retention_rate", "ctr"]:
        print(f"    {col:25s}  mean={df[col].mean():.1f}  max={df[col].max():.1f}")


if __name__ == "__main__":
    main()

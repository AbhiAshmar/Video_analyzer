"""
Video Feature Extractor
Extracts features from an uploaded video file using OpenCV (if available)
or falls back to file-size based heuristics.

Features extracted:
  - duration_seconds
  - fps
  - resolution (width x height)
  - brightness_mean (0-255)
  - motion_intensity (0-1)  — scene change rate
  - audio_present (bool)    — via file size heuristic
"""

import os
import tempfile
import math
from typing import Optional

# Try importing OpenCV; graceful fallback if not installed
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# Try importing moviepy for audio detection
try:
    from moviepy.editor import VideoFileClip
    MOVIEPY_AVAILABLE = True
except ImportError:
    MOVIEPY_AVAILABLE = False


class VideoFeatures:
    """Container for extracted video features."""

    def __init__(
        self,
        duration: float,
        fps: float,
        width: int,
        height: int,
        brightness: float,
        motion_intensity: float,
        audio_present: bool,
        file_size_mb: float,
        extraction_method: str,
    ):
        self.duration = duration
        self.fps = fps
        self.width = width
        self.height = height
        self.brightness = brightness
        self.motion_intensity = motion_intensity
        self.audio_present = audio_present
        self.file_size_mb = file_size_mb
        self.extraction_method = extraction_method

    def to_dict(self) -> dict:
        return {
            "duration_seconds": round(self.duration, 2),
            "fps": round(self.fps, 2),
            "resolution": f"{self.width}x{self.height}",
            "brightness_mean": round(self.brightness, 2),
            "motion_intensity": round(self.motion_intensity, 4),
            "audio_present": self.audio_present,
            "file_size_mb": round(self.file_size_mb, 2),
            "extraction_method": self.extraction_method,
        }

    @property
    def quality_score(self) -> float:
        """
        Heuristic quality score (0-1) based on resolution + brightness.
        Used by ML predictor as an additional feature.
        """
        res_score = min((self.width * self.height) / (1920 * 1080), 1.0)
        brightness_score = 1 - abs(self.brightness - 128) / 128
        return round((res_score * 0.6 + brightness_score * 0.4), 4)


def _fallback_features(file_bytes: bytes, filename: str) -> VideoFeatures:
    """
    Estimate features from file size when OpenCV is unavailable.
    Typical video bitrates: 1–8 Mbps → derive rough duration.
    """
    file_size_mb = len(file_bytes) / (1024 * 1024)
    assumed_bitrate_mbps = 4.0  # average for web video
    estimated_duration = max(5.0, (file_size_mb * 8) / assumed_bitrate_mbps)

    import random
    rng = random.Random(len(file_bytes))  # deterministic from file size

    return VideoFeatures(
        duration=estimated_duration,
        fps=30.0,
        width=1280,
        height=720,
        brightness=rng.uniform(80, 180),
        motion_intensity=rng.uniform(0.1, 0.6),
        audio_present=file_size_mb > 0.5,
        file_size_mb=file_size_mb,
        extraction_method="heuristic_fallback",
    )


def extract_video_features(file_bytes: bytes, filename: str = "video.mp4") -> VideoFeatures:
    """
    Main entry point. Accepts raw bytes of an uploaded video file.
    Returns a VideoFeatures object.
    """
    file_size_mb = len(file_bytes) / (1024 * 1024)

    if not CV2_AVAILABLE:
        return _fallback_features(file_bytes, filename)

    # Write to temp file for OpenCV
    suffix = os.path.splitext(filename)[-1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return _fallback_features(file_bytes, filename)

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = frame_count / fps if fps > 0 else 0.0

        if frame_count <= 0:
            cap.release()
            return _fallback_features(file_bytes, filename)

        # Sample up to 30 frames evenly for brightness + motion
        sample_count = min(30, frame_count)
        step = max(1, frame_count // sample_count)

        brightness_values = []
        prev_gray = None
        motion_scores = []

        for i in range(sample_count):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
            ret, frame = cap.read()
            if not ret:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness_values.append(float(gray.mean()))

            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                motion_scores.append(float(diff.mean()) / 255.0)
            prev_gray = gray

        cap.release()

        brightness = sum(brightness_values) / len(brightness_values) if brightness_values else 128.0
        motion_intensity = sum(motion_scores) / len(motion_scores) if motion_scores else 0.3

        # Audio detection via moviepy
        audio_present = False
        if MOVIEPY_AVAILABLE:
            try:
                clip = VideoFileClip(tmp_path)
                audio_present = clip.audio is not None
                clip.close()
            except Exception:
                audio_present = file_size_mb > 1.0  # fallback heuristic

        return VideoFeatures(
            duration=duration,
            fps=fps,
            width=width,
            height=height,
            brightness=brightness,
            motion_intensity=motion_intensity,
            audio_present=audio_present,
            file_size_mb=file_size_mb,
            extraction_method="opencv",
        )

    except Exception:
        return _fallback_features(file_bytes, filename)

    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass

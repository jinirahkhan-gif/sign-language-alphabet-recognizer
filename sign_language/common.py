"""Shared helpers for the sign language alphabet project."""

from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "landmarks.csv"
MODEL_FILE = BASE_DIR / "sign_model.joblib"
LANDMARKER_NAME = "hand_landmarker.task"
LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

FEATURES_PER_HAND = 63  # 21 landmarks x (x, y, z)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def resolve_landmarker(path_arg):
    """Find hand_landmarker.task: given path, then this folder, then cwd."""
    candidates = [Path(path_arg), BASE_DIR / path_arg, Path.cwd() / path_arg]
    for c in candidates:
        if c.is_file():
            return str(c)
    raise SystemExit(
        f"Could not find {path_arg}.\n"
        f"Put {LANDMARKER_NAME} in this folder:\n  {BASE_DIR}\n"
        f"Download link:\n  {LANDMARKER_URL}"
    )


def create_landmarker(model_path, num_hands):
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def detect(landmarker, frame_bgr, timestamp_ms):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return landmarker.detect_for_video(image, int(timestamp_ms))


def hand_features(landmarks):
    """63 numbers describing the hand SHAPE only.

    The wrist becomes the origin and the hand is scaled to unit size, so the
    same sign gives the same numbers wherever the hand is on screen and at any
    distance from the camera.
    """
    pts = np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)
    pts -= pts[0]
    scale = float(np.max(np.linalg.norm(pts[:, :2], axis=1)))
    if scale < 1e-6:
        scale = 1.0
    pts /= scale
    return pts.flatten()


def frame_features(result, num_hands):
    """Feature vector for one frame, or None if no hand is visible.

    With num_hands=2 the hands are ordered left-to-right on screen and a
    missing hand is zero-padded, so one-hand and two-hand signs both work.
    """
    if not result.hand_landmarks:
        return None
    hands = sorted(result.hand_landmarks, key=lambda lm: lm[0].x)[:num_hands]
    feats = [hand_features(h) for h in hands]
    while len(feats) < num_hands:
        feats.append(np.zeros(FEATURES_PER_HAND, dtype=np.float32))
    return np.concatenate(feats)


def draw_hands(frame, result):
    h, w = frame.shape[:2]
    for hand in result.hand_landmarks or []:
        px = [(int(p.x * w), int(p.y * h)) for p in hand]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, px[a], px[b], (200, 200, 200), 2)
        for p in px:
            cv2.circle(frame, p, 3, (80, 160, 255), -1)


class Clock:
    """Strictly increasing millisecond timestamps (VIDEO mode requires it)."""

    def __init__(self):
        import time
        self._time = time
        self._start = time.time()
        self._last = -1

    def ms(self):
        t = int((self._time.time() - self._start) * 1000)
        if t <= self._last:
            t = self._last + 1
        self._last = t
        return t

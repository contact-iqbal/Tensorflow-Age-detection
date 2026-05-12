"""
config.py — Central configuration for the Age Detection project.
Adjust these values to change model source, image size, or runtime behaviour.
"""

# ── HuggingFace model details ──────────────────────────────────────────────
HF_REPO_ID   = "Sharris/age_detection_regression"
HF_FILENAME  = "best_model.h5"

# Where the downloaded model is cached locally
MODEL_CACHE_DIR = "models"

# ── Image / preprocessing ──────────────────────────────────────────────────
IMAGE_SIZE = (224, 224)   # MobileNetV2 expected input

# ── Face detection ─────────────────────────────────────────────────────────
# OpenCV ships with several Haar-cascade XMLs; this one works well for frontal faces.
FACE_CASCADE_PATH = None  # None → auto-locate from cv2 data path

# Minimum face rectangle size (width x height in pixels) to consider valid
MIN_FACE_SIZE = (60, 60)

# Padding added around detected face before crop (fraction of face size)
FACE_PADDING = 0.20

# ── Runtime ───────────────────────────────────────────────────────────────
# Webcam device index (0 = default camera)
WEBCAM_INDEX = 0

# Frame resize for webcam preview (width, height). None = no resize.
PREVIEW_SIZE = (960, 720)

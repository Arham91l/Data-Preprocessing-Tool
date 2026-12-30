"""
=============================================================================
IMAGE CONFIG & USER-DEFINED THRESHOLDS (src_image/image_config.py)
=============================================================================
PURPOSE:
  Central configuration for the Image Data Agent Pipeline:
    1. Output directories under 'outputs/image/'.
    2. Shared Groq LLM instance (reusing GROQ_LLM from src.config).
    3. Shared ask_human() helper (supports interactive & --auto mode).
    4. USER-DEFINED MANUAL QUALITY THRESHOLDS:
       Edit `USER_QUALITY_THRESHOLDS` below to control which images are
       flagged and removed during the image quality step.
=============================================================================
"""

from pathlib import Path
from src_tabular.config import BASE_DIR, GROQ_LLM, ask_human, set_autonomous_mode

# Output folder for all image manifests, cleaned copies, sheets, splits, and preprocessed data
OUT_IMG_DIR = BASE_DIR / "outputs" / "image"
OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# USER-DEFINED MANUAL IMAGE QUALITY THRESHOLDS
# ---------------------------------------------------------------------------
# Set any threshold to a number to enforce a manual cutoff, or leave as None
# to let the pipeline compute dataset-adaptive fences (Tukey / Z-score).
#
# Example:
#   "blur_min": 50.0,       # Flag images with Laplacian variance < 50 (blurry)
#   "size_min": 64.0,       # Flag images whose shorter side < 64 px
#   "brightness_min": 15.0, # Flag very dark images (mean gray < 15)
#   "brightness_max": 240.0 # Flag overexposed images (mean gray > 240)
# ---------------------------------------------------------------------------
USER_QUALITY_THRESHOLDS: dict[str, float | None] = {
    "brightness_min": 8.0,      # Too dark (0..255 scale)
    "brightness_max": 247.0,    # Too bright / washed out (0..255 scale)
    "contrast_min": 4.0,        # Flat / low contrast (gray std)
    "blur_min": None,           # Out of focus (Laplacian variance; None = auto fence)
    "noise_max": None,          # Very noisy (high-pass residual; None = auto fence)
    "size_min": 32.0,           # Tiny image (min(width, height) in pixels)
    "entropy_min": 2.0,         # Almost blank / no information (Shannon entropy)
    "dark_clip_max": 0.95,      # Fraction of near-black pixels (0..1)
    "bright_clip_max": 0.95,    # Fraction of near-white pixels (0..1)
}

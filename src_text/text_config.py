"""
=============================================================================
TEXT CONFIG & SHARED UTILITIES (src_text/text_config.py)
=============================================================================
PURPOSE:
  Central configuration for the Text Data Agent Pipeline:
    1. Output directory under 'outputs/text/'.
    2. Shared Groq LLM instance (reusing GROQ_LLM from src.config).
    3. Shared ask_human() helper (supports interactive & --auto mode).
=============================================================================
"""

from src_tabular.config import BASE_DIR, GROQ_LLM, ask_human, set_autonomous_mode

# Output folder for all text manifests, logs, splits, and preprocessed artifacts
OUT_TEXT_DIR = BASE_DIR / "outputs" / "text"
OUT_TEXT_DIR.mkdir(parents=True, exist_ok=True)

"""
=============================================================================
MODULE 1: CENTRAL CONFIGURATION & SHARED SETTINGS (src/config.py)
=============================================================================
HOW TO UNDERSTAND THIS FILE IN 30 SECONDS:
  This file is the single control room for the entire project:
    1. Folders: Sets up 'outputs/' and 'outputs/eda/' directories.
    2. Groq LLM: Loads the API key from environment or 'secrets.toml' and initializes ChatGroq.
    3. Human Helper: Provides ask_human() for terminal questions (and --auto for headless tests).
    4. Thresholds: Defines clear statistical cutoffs (e.g., skewness > 0.5 means not bell-shaped).
=============================================================================
"""

import os
import re
from pathlib import Path
from langchain_groq import ChatGroq

# ---------------------------------------------------------------------------
# 1. DIRECTORY PATHS
# ---------------------------------------------------------------------------
# Root workspace folder (one level above 'src')
BASE_DIR = Path(__file__).resolve().parent.parent

# Folder where cleaned CSVs, JSON plans, and models are saved
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# Folder where visual EDA charts (.png) are saved
EDA_DIR = OUT_DIR / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 2. LLM CONNECTION (ChatGroq)
# ---------------------------------------------------------------------------
def _load_groq_api_key() -> str:
    """
    Finds the Groq API key:
      Step 1: Check environment variable GROQ_API_KEY.
      Step 2: If not found, read secrets.toml in the workspace root.
    """
    # Check system environment first
    env_key = os.environ.get("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key

    # Check secrets.toml file
    secrets_file = BASE_DIR / "secrets.toml"
    if secrets_file.exists():
        try:
            for line in secrets_file.read_text(encoding="utf-8").splitlines():
                clean_line = line.strip()
                if clean_line.startswith("GROQ_API_KEY"):
                    parsed_key = clean_line.split("=", 1)[1].strip().strip('"').strip("'")
                    os.environ["GROQ_API_KEY"] = parsed_key
                    return parsed_key
        except Exception as err:
            print(f"[WARN] Could not parse secrets.toml: {err}")

    # Check Streamlit Cloud st.secrets if available
    try:
        import streamlit as st
        if "GROQ_API_KEY" in st.secrets and str(st.secrets["GROQ_API_KEY"]).strip():
            key = str(st.secrets["GROQ_API_KEY"]).strip()
            os.environ["GROQ_API_KEY"] = key
            return key
    except Exception:
        pass

    return ""


# Initialize LLM instance
GROQ_KEY = _load_groq_api_key()
GROQ_MODEL_NAME = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

try:
    GROQ_LLM = ChatGroq(
        model=GROQ_MODEL_NAME,
        temperature=0.0,
        api_key=GROQ_KEY if GROQ_KEY else "placeholder-set-GROQ_API_KEY-in-secrets"
    )
except Exception as err:
    print(f"[WARN] ChatGroq initialization deferred: {err}")
    GROQ_LLM = None


# ---------------------------------------------------------------------------
# 3. INTERACTIVE HUMAN PROMPT HELPER (Human-in-the-Loop)
# ---------------------------------------------------------------------------
# When True, the pipeline answers terminal prompts automatically with safe defaults
AUTONOMOUS_MODE = False

def set_autonomous_mode(enabled: bool) -> None:
    """Turn autonomous mode on or off for batch testing."""
    global AUTONOMOUS_MODE
    AUTONOMOUS_MODE = enabled


def ask_human(prompt: str, valid_choices: set[str] | None = None) -> str:
    """
    Asks the human operator a question in the terminal with input validation.
    
    If AUTONOMOUS_MODE is enabled, chooses the recommended safe default:
      - 'Action? k = keep / c = cap' -> 'c' (conservative capping)
      - 'Remove candidates? a = all' -> 'a' (prune unneeded noise)
      - '(y/n)' or 'Approve?'        -> 'y' (approve recommendation)
      - 'EDA feedback loop'          -> 'n' (finalize dataset on first pass)
    """
    if AUTONOMOUS_MODE:
        prompt_lower = prompt.lower()
        if "action?" in prompt_lower and "k = keep" in prompt_lower:
            answer = "c"
        elif "remove these" in prompt_lower and "a = all" in prompt_lower:
            answer = "a"
        elif "chronological" in prompt_lower or "ordered" in prompt_lower:
            answer = "n"
        elif "drop" in prompt_lower and "(y/n)" in prompt_lower:
            answer = "y"
        elif "(y/n)" in prompt_lower or "approve?" in prompt_lower:
            answer = "y"
        elif "based on eda findings" in prompt_lower:
            answer = "n"
        elif "brief 1-" in prompt_lower or "description" in prompt_lower:
            answer = "Benchmark dataset"
        elif valid_choices and "" in valid_choices:
            answer = ""
        elif valid_choices:
            answer = sorted(valid_choices)[0]
        else:
            answer = ""
        print(f"[HUMAN (AUTO)] {prompt} -> {answer}")
        return answer

    # Interactive manual terminal loop
    while True:
        user_input = input(f"[HUMAN] {prompt} ").strip()
        if valid_choices is None:
            return user_input
        if user_input.lower() in valid_choices:
            return user_input.lower()
        print(f"   [!] Invalid choice. Please choose one of: {sorted(valid_choices)}")


# ---------------------------------------------------------------------------
# 4. STATISTICAL THRESHOLDS & RULES OF THUMB
# ---------------------------------------------------------------------------
# Missing values
MISSING_DROP_THRESHOLD = 0.60   # If a column is >60% missing, prompt to drop it
ALPHA_SIGNIFICANCE = 0.05       # 95% confidence cutoff for p-values
STRUCT_MIN_ROWS = 5             # Need at least 5 missing rows to check structural rules
PROBE_MIN_ROWS = 30             # Need at least 30 missing rows for statistical MAR probes

# Outlier detection
SKEW_LIMIT = 0.5                # |skew| < 0.5 means bell-shaped (use Z-score)
KURT_LIMIT = 1.0                # |kurtosis| < 1.0 means bell-shaped
Z_LIMIT = 3.0                   # Z-score cutoff: +/- 3 standard deviations
IQR_K = 3.0                     # Tukey far-out fence multiplier (Q3 + 3*IQR)
MAX_OUTLIER_FRAC = 0.10         # If >10% rows flagged, it's a natural distribution tail, not errors
CONFIRM_DROP_FRAC = 0.01        # Deleting >1% of rows requires double-confirmation

# Feature selection
NEAR_CONST_THRESHOLD = 0.99     # Columns with >=99% identical values are useless noise
CORR_PAIR_THRESHOLD = 0.90      # Correlation >= 0.90 means two features are redundant duplicates
CAT_PAIR_THRESHOLD = 0.95       # Cramer's V >= 0.95 means two categorical features are redundant

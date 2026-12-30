"""
=============================================================================
MODULE 2: DATASET LOADER & DEDUPLICATION (src/loader_dedup.py)
=============================================================================
HOW TO UNDERSTAND THIS FILE IN 30 SECONDS:
  This file handles the very first two steps of the pipeline:
    Step 1 (Load): Reads CSV/TSV files safely. Tries multiple encodings (UTF-8, Latin-1)
                   so Windows/Excel files never crash, and trims messy header spaces.
    Step 2 (Dedup): Finds and removes exact duplicate rows before any splitting.
                    Why? If duplicate rows exist, one copy might end up in train and 
                    the other in test, causing data leakage!
=============================================================================
"""

import os
from pathlib import Path
import pandas as pd
from langchain_core.tools import tool

from src_tabular.config import OUT_DIR


# ---------------------------------------------------------------------------
# 1. FILE SAVING HELPER
# ---------------------------------------------------------------------------
def save_dataset(df: pd.DataFrame, source_path: str, stage_suffix: str) -> str:
    """
    Saves a copy of the dataframe into the 'outputs/' folder with a clear name.
    Example: 'train.csv' + 'dedup' -> 'outputs/train_dedup.csv'.
    """
    source_stem = Path(source_path).stem
    output_filepath = OUT_DIR / f"{source_stem}_{stage_suffix}.csv"
    df.to_csv(output_filepath, index=False)
    return str(output_filepath)


# ---------------------------------------------------------------------------
# 2. SAFE DATASET LOADING (Multi-Encoding Fallback)
# ---------------------------------------------------------------------------
def load_dataset(file_path: str, separator: str | None = None) -> pd.DataFrame:
    """
    Loads a CSV/TSV table into a pandas DataFrame.
    
    Why this is safe:
      1. Tries standard UTF-8 first.
      2. If that fails (e.g., Excel file on Windows), tries UTF-8-SIG and Latin-1.
      3. Automatically strips whitespace from column headers (e.g., ' Age ' -> 'Age').
    """
    if not file_path.lower().endswith((".csv", ".tsv", ".txt")):
        raise ValueError(f"Expected a .csv, .tsv, or .txt file, but got: {file_path}")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    # Try common encodings in order
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(file_path, sep=separator, engine="python", encoding=encoding)
            # Clean messy column names (e.g. ' Class variable' -> 'Class variable')
            df.columns = df.columns.str.strip()
            return df
        except UnicodeDecodeError:
            continue

    raise ValueError(f"Could not read '{file_path}' using utf-8, utf-8-sig, or latin-1 encodings.")


def load_raw(file_path: str) -> pd.DataFrame:
    """
    Loads data keeping literal words like 'None', 'NA', or '?' as real strings.
    
    Why:
      Standard pandas converts 'None' into NaN. But in housing data, 'None' for Garage
      means 'No Garage' (a real category). We keep strings intact so our missing-value
      module can examine them properly. Only completely blank cells become NaN.
    """
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(
                file_path,
                sep=None,
                engine="python",
                encoding=encoding,
                keep_default_na=False,   # Don't convert 'NA' or 'None' to NaN automatically
                na_values=[""]           # Only empty string is NaN
            )
            df.columns = df.columns.str.strip()
            return df
        except UnicodeDecodeError:
            continue

    raise ValueError(f"Could not raw-load '{file_path}' with supported encodings.")


# ---------------------------------------------------------------------------
# 3. DUPLICATE ROW HANDLING
# ---------------------------------------------------------------------------
def count_duplicates(df: pd.DataFrame) -> int:
    """Returns the total number of duplicate rows."""
    return int(df.duplicated().sum())


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removes identical rows, keeping the first occurrence and resetting the index.
    """
    return df.drop_duplicates().reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. LANGCHAIN AGENT TOOLS
# ---------------------------------------------------------------------------
@tool
def load_dataset_tool(path: str) -> str:
    """
    Inspect a dataset file path: returns row count, column count, column names, and data types.
    """
    df = load_dataset(path)
    return (
        f"Loaded {len(df)} rows × {len(df.columns)} columns from '{path}'.\n"
        f"Columns: {list(df.columns)}\n"
        f"Dtypes: {df.dtypes.astype(str).to_dict()}"
    )


@tool
def check_duplicates_tool(path: str) -> str:
    """
    Reports how many duplicate rows exist in the dataset without modifying it.
    """
    df = load_dataset(path)
    duplicate_count = count_duplicates(df)
    if duplicate_count == 0:
        return f"No duplicate rows found in '{path}' ({len(df)} total rows)."
    pct = (duplicate_count / len(df)) * 100
    return f"{duplicate_count} duplicate rows found ({pct:.1f}% of {len(df)} total rows)."


@tool
def remove_duplicates_tool(path: str) -> str:
    """
    Removes duplicate rows and saves a cleaned file 'outputs/<dataset>_dedup.csv'.
    """
    df = load_dataset(path)
    cleaned_df = remove_duplicates(df)
    dropped_count = len(df) - len(cleaned_df)

    if dropped_count == 0:
        return f"No duplicate rows found. Dataset unchanged. Continue with: {path}"

    saved_path = save_dataset(cleaned_df, path, "dedup")
    return (
        f"Removed {dropped_count} duplicate rows ({len(df)} -> {len(cleaned_df)}).\n"
        f"Cleaned file: {saved_path}"
    )

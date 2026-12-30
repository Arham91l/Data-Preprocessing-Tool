"""
=============================================================================
MODULE 4: PIPELINE SETUP, SPLIT & LEAKAGE CHECK (src/fe_setup.py)
=============================================================================
HOW TO UNDERSTAND THIS FILE IN 30 SECONDS:
  This corresponds to 'FE-0' (Feature Engineering Setup):
    Step 1 (Target & Task): Asks/identifies if the target is Classification (yes/no) or Regression (price).
    Step 2 (Leakage Audit): Checks if any column trivially copies the target (e.g. 'alive' in Titanic).
                            If found, prompts the user to drop it before it ruins the model!
    Step 3 (Train/Test Split): Splits the data BEFORE any imputation or outlier clipping happens.
                               Why? If you impute before splitting, test data leaks into train!
    Step 4 (Column Profiling): Classifies each column as binary, categorical, numeric, or date.
    Step 5 (Config Export): Writes 'fe_config.json' with train/test file paths for all later steps.
=============================================================================
"""

import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from langchain_core.tools import tool

from src_tabular.config import OUT_DIR, ask_human

# Model family abbreviations
MODEL_FAMILIES = {
    "t": "tree",       # Random Forest, XGBoost, LightGBM (doesn't require feature scaling)
    "l": "linear",     # Logistic Regression, Ridge, Lasso (requires scaled features)
    "d": "distance",   # k-NN, SVM (requires scaled features)
    "n": "neural"      # Deep neural nets / MLPs (requires normalization)
}


# ---------------------------------------------------------------------------
# 1. COLUMN PROFILING
# ---------------------------------------------------------------------------
def col_type(series: pd.Series) -> str:
    """
    Profiles a single column into its role:
      - 'binary': 2 unique values (e.g. Sex: Male/Female)
      - 'id': Unique sequence (e.g. PassengerId, UUID)
      - 'numeric_discrete': Whole numbers with few levels (e.g. Pclass: 1, 2, 3)
      - 'numeric_continuous': Continuous measurements (e.g. Fare: $7.25, $53.10)
      - 'datetime': Parseable dates
      - 'categorical_low': Categories with <= 20 unique values (e.g. Embarked)
      - 'categorical_high': Categories with > 20 unique values (e.g. Neighborhood)
    """
    total_rows = len(series)
    unique_count = series.nunique(dropna=True)

    if unique_count == 0:
        return "empty"
    if pd.api.types.is_bool_dtype(series) or unique_count <= 2:
        return "binary"

    if pd.api.types.is_numeric_dtype(series):
        # High uniqueness integer -> likely an ID or row number
        if pd.api.types.is_integer_dtype(series) and (unique_count / total_rows) > 0.95:
            return "id"
        return "numeric_discrete" if unique_count <= 10 else "numeric_continuous"

    # String / Categorical column
    clean_strings = series.dropna().astype(str)
    
    # Check if string parses as dates
    if clean_strings.str.contains(r"\d").mean() >= 0.85:
        parsed_dates = pd.to_datetime(clean_strings.head(200), errors="coerce")
        if parsed_dates.notna().mean() >= 0.85:
            return "datetime"

    if (unique_count / total_rows) > 0.95:
        return "id"

    return "categorical_low" if unique_count <= 20 else "categorical_high"


# ---------------------------------------------------------------------------
# 2. TARGET LEAKAGE DETECTION
# ---------------------------------------------------------------------------
def check_target_leakage(df: pd.DataFrame, target_col: str, task_type: str) -> list[str]:
    """
    Detects features that suspiciously reproduce the target directly:
      Example: 'alive' in Titanic has 100% correlation with 'survived'.
      If trained on 'alive', the model learns nothing real and collapses in production.
    """
    leaking_columns = []
    target_series = df[target_col]

    for col in df.columns:
        if col == target_col:
            continue

        feature_series = df[col]
        # Skip high-cardinality text or IDs for leak checks
        if feature_series.nunique() > 50:
            continue

        try:
            # Check correlation if both are numeric
            if pd.api.types.is_numeric_dtype(feature_series) and pd.api.types.is_numeric_dtype(target_series):
                corr = abs(feature_series.corr(target_series, method="spearman"))
                if corr >= 0.99:
                    leaking_columns.append(col)
            else:
                # For categoricals: check if feature perfectly separates target classes
                crosstab = pd.crosstab(feature_series, target_series, normalize="index")
                if (crosstab.max(axis=1) >= 0.999).mean() >= 0.95:
                    leaking_columns.append(col)
        except Exception:
            continue

    return leaking_columns


# ---------------------------------------------------------------------------
# 3. SPLIT DATA (Stratified, Grouped, Chronological, or Random)
# ---------------------------------------------------------------------------
def split_data(
    df: pd.DataFrame,
    target_col: str,
    task_type: str,
    test_percent: float = 20.0,
    is_chronological: bool = False,
    group_col: str = ""
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Splits the dataset into Train and Test partitions:
      1. Chronological: Keeps the last 20% rows for test (for time-series/stock data).
      2. Grouped: Keeps all records for a patient/user in either train or test (no entity leak).
      3. Stratified: Keeps identical class balance in train and test (for classification).
      4. Random: Standard 80/20 split (for regression).
    """
    test_fraction = test_percent / 100.0

    # Option 1: Chronological split
    if is_chronological:
        split_idx = int(len(df) * (1 - test_fraction))
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()
        return train_df, test_df, "chronological (last records = test)"

    # Option 2: Grouped split (by patient_id, user_id)
    if group_col and group_col in df.columns:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=42)
        train_idx, test_idx = next(splitter.split(df, groups=df[group_col]))
        train_df = df.iloc[train_idx].copy()
        test_df = df.iloc[test_idx].copy()
        return train_df, test_df, f"grouped by '{group_col}'"

    # Option 3: Stratified split for classification
    if task_type == "classification" and target_col and target_col in df.columns:
        target_counts = df[target_col].value_counts()
        # Stratification requires at least 2 samples per class
        if (target_counts >= 2).all():
            train_df, test_df = train_test_split(
                df, test_size=test_fraction, random_state=42, stratify=df[target_col]
            )
            return train_df, test_df, "stratified random"

    # Option 4: Standard random split
    train_df, test_df = train_test_split(df, test_size=test_fraction, random_state=42)
    return train_df, test_df, "random"


# ---------------------------------------------------------------------------
# 4. MAIN AGENT TOOL: fe_setup
# ---------------------------------------------------------------------------
@tool
def fe_setup(path: str, target: str = "") -> str:
    """
    Configures task (classification/regression), checks target leakage, splits train/test,
    and exports 'outputs/<dataset>_train.csv', 'outputs/<dataset>_test.csv', and 'fe_config.json'.
    """
    df = pd.read_csv(path)
    print(f"\n======================================================================")
    print(f"[FE-SETUP & LEAKAGE CHECK] Preparing: {path} ({len(df)} rows × {len(df.columns)} cols)")
    print(f"======================================================================")

    # 1. Resolve Target Column
    target_col = target.strip()
    if not target_col or target_col not in df.columns:
        target_col = ask_human(f"Target column name (available: {list(df.columns)}):")
    if target:
            miss = int(df[target].isna().sum())
            if miss and ask_human(f"{miss} rows have no target. Drop them? (y/n)", {"y", "n"}) == "y":
                df = df.dropna(subset=[target]).reset_index(drop=True)
                
    # 2. Determine Task Type (Classification vs. Regression)
    unique_target_values = df[target_col].nunique(dropna=True)
    is_numeric_target = pd.api.types.is_numeric_dtype(df[target_col])
    default_task = "regression" if (is_numeric_target and unique_target_values > 15) else "classification"

    task_choice = ask_human(f"Task type? c = classification / r = regression (suggested: {default_task}). Enter = suggested:", {"c", "r", ""})
    if task_choice == "c":
        task_type = "classification"
    elif task_choice == "r":
        task_type = "regression"
    else:
        task_type = default_task

    if task_type == "classification":
        class_proportions = df[target_col].value_counts(normalize=True).round(3).to_dict()
        print(f"\nTarget Class Distribution: {class_proportions}")

    # 3. Model Family Choice
    family_choice = ask_human("Model family? t = tree (RF/XGBoost/LightGBM) / l = linear / d = distance (kNN/SVM) / n = neural net. Enter = t:", {"t", "l", "d", "n", ""})
    model_family = MODEL_FAMILIES.get(family_choice, "tree")

    # 4. Split Parameters
    split_pct_str = ask_human("Test split fraction (percent, e.g. 20). Enter = 20:")
    try:
        split_pct = float(split_pct_str) if split_pct_str else 20.0
    except ValueError:
        split_pct = 20.0

    is_chrono = ask_human("Are rows ordered chronologically (stock prices, time series logs)? (y/n)", {"y", "n"}) == "y"
    group_col = ask_human("Group column (e.g. patient_id: the same entity must NOT appear in both train & test), or Enter:")

    # 5. Split Dataset
    train_df, test_df, split_method = split_data(df, target_col, task_type, split_pct, is_chrono, group_col)
    print(f"\n[Split Complete] Method: {split_method} -> Train: {len(train_df)}, Test: {len(test_df)}")

    # 6. Profile Column Types on Train Partition
    column_profiles = {col: col_type(train_df[col]) for col in train_df.columns if col != target_col}
    grouped_profiles = {}
    for col, ctype in column_profiles.items():
        grouped_profiles.setdefault(ctype, []).append(col)

    print("\nColumn Profiles (Train):")
    for ctype, cols in sorted(grouped_profiles.items()):
        print(f"   {ctype:<20}: {cols}")

    # 7. Check for Direct Target Leakage
    leaking_cols = check_target_leakage(train_df, target_col, task_type)
    dropped_leaks = []
    if leaking_cols:
        for leak_col in leaking_cols:
            print(f"\n[WARNING] Potential Target Leakage: '{leak_col}' reproduces the target with score ~1.0!")
            if ask_human(f"Drop leaking column '{leak_col}' from both train & test? (y/n)", {"y", "n"}) == "y":
                train_df = train_df.drop(columns=[leak_col])
                test_df = test_df.drop(columns=[leak_col])
                column_profiles.pop(leak_col, None)
                dropped_leaks.append(leak_col)

    # 8. Save Split Datasets and Configuration
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(exist_ok=True)
    stem = Path(path).stem

    train_path = out_dir / f"{stem}_train.csv"
    test_path = out_dir / f"{stem}_test.csv"
    config_path = out_dir / f"{stem}_fe_config.json"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    config_data = {
        "dataset_name": stem,
        "target": target_col,
        "task": task_type,
        "model_family": model_family,
        "split_method": split_method,
        "group_col": group_col,
        "train": str(train_path),
        "test": str(test_path),
        "column_types": column_profiles,
        "dropped_leaks": dropped_leaks
    }
    config_path.write_text(json.dumps(config_data, indent=2), encoding="utf-8")

    return (
        f"[STEP 4: FE_SETUP & SPLIT]\n"
        f"Configured task={task_type}, family={model_family}, split={split_method}, train_rows={len(train_df)}, test_rows={len(test_df)}\n"
        f"Train: {train_path}\n"
        f"Test: {test_path}\n"
        f"Config: {config_path}"
    )

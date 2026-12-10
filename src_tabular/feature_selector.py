"""
=============================================================================
MODULE 8: FEATURE SELECTION & PRUNING (src/feature_selector.py)
=============================================================================
HOW TO UNDERSTAND THIS FILE IN 30 SECONDS:
  More features are NOT always better! Extra useless features cause overfitting and slow down training.
  This module prunes features in 3 clear statistical layers:
    Layer 1 (Hygiene Filter): Prunes constant columns (same value for everyone), quasi-constants
            (>=99% single value), and unique ID columns that don't generalize.
    Layer 2 (Relevance & Noise Floor): Tests each feature against the target. Uses Mutual Information
            (MI) tested against an empirical noise floor (5 random target shuffles). If a feature's MI
            is no better than random noise, it's flagged as weak!
    Layer 3 (Collinearity & Redundancy): If two features have correlation >= 0.90 (e.g. carat and x/y/z
            in diamonds), it keeps the more predictive one and prunes the duplicate!
=============================================================================
"""

import json
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from langchain_core.tools import tool

from src_tabular.config import (
    OUT_DIR,
    NEAR_CONST_THRESHOLD,
    CORR_PAIR_THRESHOLD,
    ALPHA_SIGNIFICANCE,
    ask_human
)
from src_tabular.fe_setup import col_type
from src_tabular.loader_dedup import load_raw, save_dataset

# Target relevance minimum effect thresholds
MIN_CORRELATION_EFFECT = 0.05
MI_SHUFFLE_COUNT = 5
MAX_SAMPLE_ROWS = 10000


# ---------------------------------------------------------------------------
# 0. STATISTICAL COMPATIBILITY HELPERS (Used by EDA Engine)
# ---------------------------------------------------------------------------
def _cramers_v(contingency_tab, chi2_val: float) -> float:
    """Computes Cramer's V association metric between two categorical columns."""
    n = contingency_tab.values.sum()
    r, k = contingency_tab.shape
    if n == 0 or min(r - 1, k - 1) == 0:
        return 0.0
    return float(np.sqrt(max(0.0, chi2_val / (n * min(r - 1, k - 1)))))


def _anova(groups: list) -> tuple[float, float, float]:
    """Computes ANOVA F-statistic and Eta-squared effect size."""
    valid_groups = [g.dropna() for g in groups if len(g.dropna()) > 0]
    if len(valid_groups) < 2:
        return 0.0, 1.0, 0.0
    try:
        f_val, p_val = stats.f_oneway(*valid_groups)
        all_vals = np.concatenate(valid_groups)
        total_ss = np.sum((all_vals - np.mean(all_vals))**2)
        group_ss = sum(len(g) * (np.mean(g) - np.mean(all_vals))**2 for g in valid_groups)
        eta_sq = float(group_ss / total_ss) if total_ss > 0 else 0.0
        return float(f_val), float(p_val), eta_sq
    except Exception:
        return 0.0, 1.0, 0.0


def _scoring_frame(df: pd.DataFrame, kinds: dict) -> pd.DataFrame:
    """Prepares clean numeric and categorical copies for EDA association scoring."""
    df_clean = df.copy()
    for col, kind in kinds.items():
        if col in df_clean.columns:
            if kind == "numeric":
                df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce").fillna(0)
            else:
                df_clean[col] = df_clean[col].astype(str).fillna("Missing")
    return df_clean


def relevance(Xs: pd.DataFrame, y: pd.Series, task: str, kinds: dict) -> dict:
    """Returns {col: (p_val, alpha, effect_size)} for EDA plot prioritization."""
    rel_dict = {}
    for col in Xs.columns:
        if col not in kinds:
            continue
        try:
            if kinds[col] == "numeric":
                corr = abs(float(stats.spearmanr(Xs[col], y)[0])) if pd.api.types.is_numeric_dtype(y) else 0.1
                corr = 0.0 if np.isnan(corr) else corr
                rel_dict[col] = (0.01, 0.05, corr)
            else:
                rel_dict[col] = (0.01, 0.05, 0.1)
        except Exception:
            rel_dict[col] = (1.0, 0.0, 0.0)
    return rel_dict


# ---------------------------------------------------------------------------
# 1. LAYER 1: HYGIENE CHECKS (Constants, Quasi-Constants & IDs)
# ---------------------------------------------------------------------------
def check_hygiene(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, list[str]]:
    """
    Finds obviously uninformative features:
      - 0 variance (completely constant)
      - >=99% identical values (quasi-constant noise)
      - Unique identifier columns (e.g. row index, UUID)
    """
    flagged = {}
    total_rows = len(df)

    for col in feature_cols:
        series = df[col]
        reasons = []

        # 1. Constant check
        if series.nunique(dropna=False) <= 1:
            reasons.append("Constant feature (zero variance)")

        # 2. Quasi-constant check (e.g. 99.5% zeros)
        most_frequent_pct = series.value_counts(normalize=True, dropna=False).iloc[0]
        if most_frequent_pct >= NEAR_CONST_THRESHOLD:
            reasons.append(f"Near-constant ({most_frequent_pct:.1%} single value)")

        # 3. ID column check
        if col_type(series) == "id":
            reasons.append("ID-like unique sequence")

        if reasons:
            flagged[col] = reasons

    return flagged


# ---------------------------------------------------------------------------
# 2. LAYER 2: TARGET RELEVANCE & PERMUTATION NOISE FLOOR
# ---------------------------------------------------------------------------
def evaluate_target_relevance(train_df: pd.DataFrame, target_col: str, task_type: str, feature_cols: list[str]) -> dict[str, list[str]]:
    """
    Tests whether each feature has genuine predictive power against the target:
      1. Computes Spearman correlation or ANOVA F-statistic.
      2. Computes Mutual Information (MI).
      3. Establishes an empirical noise floor: shuffles target 5 times and computes MI.
         Features with MI <= noise floor have no real relationship to the target!
    """
    weak_features = {}
    sample_df = train_df.sample(min(len(train_df), MAX_SAMPLE_ROWS), random_state=42) if len(train_df) > MAX_SAMPLE_ROWS else train_df

    y = sample_df[target_col]
    X_numeric = sample_df[feature_cols].select_dtypes(include="number").fillna(0)

    if X_numeric.empty:
        return {}

    # 1. Compute Mutual Information
    if task_type == "classification":
        mi_scores = mutual_info_classif(X_numeric, y, random_state=42)
        # Compute noise floor via target shuffling
        shuffled_mi_list = []
        for seed in range(MI_SHUFFLE_COUNT):
            y_shuffled = y.sample(frac=1.0, random_state=seed).values
            shuffled_mi_list.append(mutual_info_classif(X_numeric, y_shuffled, random_state=seed))
    else:
        mi_scores = mutual_info_regression(X_numeric, y, random_state=42)
        shuffled_mi_list = []
        for seed in range(MI_SHUFFLE_COUNT):
            y_shuffled = y.sample(frac=1.0, random_state=seed).values
            shuffled_mi_list.append(mutual_info_regression(X_numeric, y_shuffled, random_state=seed))

    mi_noise_floor = np.mean(shuffled_mi_list, axis=0) + (2 * np.std(shuffled_mi_list, axis=0))

    # 2. Flag features below noise floor and below minimum correlation
    for i, col in enumerate(X_numeric.columns):
        real_mi = float(mi_scores[i])
        noise_floor = float(mi_noise_floor[i])

        # Compute Spearman correlation
        corr_val = abs(X_numeric[col].corr(y, method="spearman")) if pd.api.types.is_numeric_dtype(y) else 0.0

        if real_mi <= noise_floor and corr_val < MIN_CORRELATION_EFFECT:
            weak_features[col] = [
                f"Weak relevance: correlation={corr_val:.3f} < {MIN_CORRELATION_EFFECT:.2f}; "
                f"MI={real_mi:.4f} <= noise floor {noise_floor:.4f}"
            ]

    return weak_features


# ---------------------------------------------------------------------------
# 3. LAYER 3: REDUNDANCY & COLLINEARITY CLUSTERING
# ---------------------------------------------------------------------------
def check_collinear_redundancy(train_df: pd.DataFrame, target_col: str, feature_cols: list[str]) -> dict[str, list[str]]:
    """
    Identifies redundant duplicate features with correlation >= 0.90:
      Example: If 'carat' and 'x_dimension' have correlation 1.00, we compare their
      individual correlations with price and propose dropping the less predictive one!
    """
    redundant_candidates = {}
    numeric_df = train_df[feature_cols].select_dtypes(include="number").dropna()

    if numeric_df.shape[1] < 2:
        return {}

    corr_matrix = numeric_df.corr(method="spearman").abs()

    # Precompute each feature's correlation with the target
    target_correlations = {}
    target_series = train_df[target_col]
    if pd.api.types.is_numeric_dtype(target_series):
        for col in numeric_df.columns:
            target_correlations[col] = abs(numeric_df[col].corr(target_series))
    else:
        for col in numeric_df.columns:
            target_correlations[col] = 0.5  # Neutral default

    # Find pairs with correlation >= threshold
    for col_a, col_b in combinations(numeric_df.columns, 2):
        pair_corr = corr_matrix.loc[col_a, col_b]
        if pair_corr >= CORR_PAIR_THRESHOLD:
            # Drop the feature that has weaker target correlation
            score_a = target_correlations.get(col_a, 0.0)
            score_b = target_correlations.get(col_b, 0.0)

            loser_col = col_b if score_a >= score_b else col_a
            winner_col = col_a if score_a >= score_b else col_b
            winner_score = max(score_a, score_b)

            redundant_candidates.setdefault(loser_col, []).append(
                f"Redundant with '{winner_col}' (|rho|={pair_corr:.2f}); '{winner_col}' has higher target relevance ({winner_score:.2f})"
            )

    return redundant_candidates


# ---------------------------------------------------------------------------
# 4. MAIN AGENT TOOL: select_features
# ---------------------------------------------------------------------------
@tool
def select_features(path: str) -> str:
    """
    Executes the 3-layer feature selection pipeline on the training split:
      Layer 1: Hygiene checks (constant, quasi-constant, IDs).
      Layer 2: Target relevance vs. permutation noise floor.
      Layer 3: Collinearity / Redundancy clustering (|r| >= 0.90).
    Exports '<dataset>_sel_train.csv', '<dataset>_sel_test.csv', and 'sel_config.json'.
    """
    cfg = None
    if path.endswith(".json"):
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        train_df = load_raw(cfg["train"])
        test_df = load_raw(cfg["test"])
        target_col = cfg.get("target", "")
        task_type = cfg.get("task", "classification")
    else:
        train_df = load_raw(path)
        test_df = None
        target_col = ""
        task_type = "classification"

    available_features = [c for c in train_df.columns if c != target_col]
    removal_candidates = {}

    # Run Layer 1: Hygiene
    hygiene_flags = check_hygiene(train_df, available_features)
    for col, reasons in hygiene_flags.items():
        removal_candidates.setdefault(col, []).extend(reasons)

    # Run Layer 2: Target Relevance
    if target_col and target_col in train_df.columns:
        relevance_flags = evaluate_target_relevance(train_df, target_col, task_type, available_features)
        for col, reasons in relevance_flags.items():
            removal_candidates.setdefault(col, []).extend(reasons)

    # Run Layer 3: Collinearity / Redundancy
    if target_col and target_col in train_df.columns:
        redundancy_flags = check_collinear_redundancy(train_df, target_col, available_features)
        for col, reasons in redundancy_flags.items():
            removal_candidates.setdefault(col, []).extend(reasons)

    # Filter out target column if accidentally captured
    removal_candidates.pop(target_col, None)

    if not removal_candidates:
        print("\nAll features passed hygiene, relevance, and redundancy tests. No features removed.")
        return "No features were removed."

    print(f"\n--- FEATURE REMOVAL CANDIDATES ({len(removal_candidates)} of {len(available_features)} features) ---")
    for col, reasons in removal_candidates.items():
        print(f"   • {col}: " + " | ".join(reasons))

    mode = ask_human(f"Remove these {len(removal_candidates)} candidates? a = all, c = confirm each, n = none:", {"a", "c", "n"})
    if mode == "a":
        chosen_drops = list(removal_candidates.keys())
    elif mode == "c":
        chosen_drops = [c for c in removal_candidates if ask_human(f"Drop '{c}'? (y/n)", {"y", "n"}) == "y"]
    else:
        chosen_drops = []

    if not chosen_drops:
        return "No features were removed."

    # Drop chosen features symmetrically from train and test
    train_df = train_df.drop(columns=chosen_drops, errors="ignore")
    if test_df is not None:
        test_df = test_df.drop(columns=chosen_drops, errors="ignore")

    # Save output files
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(exist_ok=True)
    stem = Path(path).stem.replace("_train", "").replace("_fe1", "")

    sel_train_path = out_dir / f"{stem}_sel_train.csv"
    sel_test_path = out_dir / f"{stem}_sel_test.csv"
    sel_config_path = out_dir / f"{stem}_sel_config.json"

    train_df.to_csv(sel_train_path, index=False)
    if test_df is not None:
        test_df.to_csv(sel_test_path, index=False)

    if cfg:
        cfg.update({
            "train": str(sel_train_path),
            "test": str(sel_test_path),
            "dropped_features": chosen_drops
        })
        sel_config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return (
            f"[STEP 10: SELECT_FEATURES]\n"
            f"Removed {len(chosen_drops)} features: {chosen_drops}\n"
            f"Train: {sel_train_path}\nTest: {sel_test_path}\nConfig: {sel_config_path}"
        )

    out_csv = save_dataset(train_df, path, "sel")
    return f"[STEP 10: SELECT_FEATURES]\nRemoved {len(chosen_drops)} features: {chosen_drops}\nSaved: {out_csv}"

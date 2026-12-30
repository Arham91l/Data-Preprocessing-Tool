"""
=============================================================================
MODULE 6: LAYERED OUTLIER DETECTION & REMEDIATION (src/outlier_handler.py)
=============================================================================
HOW TO UNDERSTAND THIS FILE IN 30 SECONDS:
  Outliers are not all errors! A $10M mansion is unusual, but real. A negative age is impossible.
  This file handles outliers in 3 distinct layers:
    Layer 1 (Domain Physical Rules): Catches impossible values (e.g. Age < 0 or BMI > 100).
    Layer 2 (Shape-Adaptive Fences):
            - Normal/Bell-shaped data: Uses Z-score (+/- 3 standard deviations).
            - Skewed/Long-tailed data: Uses Tukey IQR far-out fences (Q3 + 3*IQR). Why? Z-score would
              cut off valid long tails!
    Layer 3 (The Canary Contest): Pits Isolation Forest against Local Outlier Factor (LOF) by planting
            1% synthetic corruptions. Whichever algorithm catches more corruptions wins!
    Layer 4 (Apply to Test Split): Enforces train caps and anomaly flags onto the test partition.
=============================================================================
"""

import json
from pathlib import Path
from typing import Literal, Union, Any
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from langchain_core.tools import tool

from src_tabular.config import (
    OUT_DIR,
    SKEW_LIMIT,
    KURT_LIMIT,
    Z_LIMIT,
    IQR_K,
    MAX_OUTLIER_FRAC,
    GROQ_LLM,
    ask_human
)
from src_tabular.loader_dedup import load_raw, save_dataset

# Minimum samples needed to compute statistical outlier fences
MIN_VALID_ROWS = 20
MAX_DISCRETE_LEVELS = 10
MULTI_OUTLIER_FRACTION = 0.01  # Flag top 1% multivariate anomalies


# ---------------------------------------------------------------------------
# 1. LAYER 1: DOMAIN VALIDITY RULES (Impossible Values)
# ---------------------------------------------------------------------------
class Rule(BaseModel):
    """Pydantic model representing a physical or domain validity constraint."""
    column: str = ""
    kind: Literal["range", "allowed", "expr"]
    min: float | None = None
    max: float | None = None
    allowed: list[Union[str, int, float]] | None = None
    expr: str | None = None
    reason: str = ""
    source: str = "human"


class RuleList(BaseModel):
    rules: list[Rule] = Field(default_factory=list)


def check_rule_violations(df: pd.DataFrame, rule: Rule) -> pd.Series:
    """Returns a boolean Series where True indicates a row violates the rule."""
    is_violation = pd.Series(False, index=df.index)
    if rule.column not in df.columns:
        return is_violation

    col_data = df[rule.column]
    try:
        if rule.kind == "range":
            if rule.min is not None:
                is_violation |= col_data < rule.min
            if rule.max is not None:
                is_violation |= col_data > rule.max
        elif rule.kind == "allowed" and rule.allowed:
            is_violation = col_data.notna() & ~col_data.isin(rule.allowed)
        elif rule.kind == "expr" and rule.expr:
            is_violation = ~df.eval(rule.expr).astype(bool)
    except Exception:
        return pd.Series(False, index=df.index)

    return is_violation


def domain_rules_step(df: pd.DataFrame, exclude_cols: list[str], log_messages: list) -> tuple[pd.DataFrame, list[Rule]]:
    """Prompts human and LLM for domain physical bounds."""
    accepted_rules = []

    # Ask if LLM should propose domain bounds based on dataset context
    if ask_human("Let ChatGroq propose domain rules based on column statistics? (y/n)", {"y", "n"}) == "y":
        dataset_desc = ask_human("Brief 1-line description of the dataset:")
        try:
            prompt = (
                f"You are a Senior Data Scientist. Dataset description: '{dataset_desc}'.\n"
                f"Exact columns and statistics:\n{df.describe().to_string()}\n"
                f"Propose at most 5 realistic physical domain rules (e.g. 0 <= age <= 120).\n"
                f"STRICT GROUNDING RULE: Use ONLY exact column names present in the statistics table above.\n"
                f'Respond ONLY with valid JSON matching: {{"rules": [{{"column": "...", "kind": "range", "min": 0, "max": 100, "reason": "..."}}]}}'
            )
            structured_llm = GROQ_LLM.with_structured_output(RuleList, method="json_mode")
            llm_result = structured_llm.invoke(prompt)
            for rule in (llm_result.rules if llm_result else []):
                violations = check_rule_violations(df, rule)
                if violations.any():
                    if ask_human(f"Accept rule: '{rule.column}' bounds [{rule.min}, {rule.max}]? (y/n)", {"y", "n"}) == "y":
                        accepted_rules.append(rule)
        except Exception as err:
            print(f"[LLM Rules Proposal Failed]: {err}")

    # Apply accepted domain rules
    for rule in accepted_rules:
        bad_mask = check_rule_violations(df, rule)
        count = int(bad_mask.sum())
        if count == 0:
            continue

        print(f"\nRule on '{rule.column}': flagged {count} violations ({count/len(df):.1%})")
        action = ask_human("Action? c = clip to limits / d = drop rows / n = set to NaN / k = keep:", {"c", "d", "n", "k"})
        if action == "c" and rule.kind == "range":
            df[rule.column] = df[rule.column].clip(lower=rule.min, upper=rule.max)
            log_messages.append(f"Domain: clipped {count} values in '{rule.column}' to [{rule.min}, {rule.max}]")
        elif action == "d":
            df = df.drop(index=df.index[bad_mask])
            log_messages.append(f"Domain: dropped {count} rows violating '{rule.column}'")
        elif action == "n":
            df.loc[bad_mask, rule.column] = np.nan
            log_messages.append(f"Domain: set {count} invalid values in '{rule.column}' to NaN")

    return df, accepted_rules


# ---------------------------------------------------------------------------
# 2. LAYER 2: SHAPE-ADAPTIVE UNIVARIATE OUTLIER FENCES
# ---------------------------------------------------------------------------
def compute_univariate_fences(series: pd.Series) -> dict:
    """
    Computes outlier fences based on distribution shape:
      - Normal / Bell-shaped (|skew| < 0.5): Uses Z-score (mu +/- 3*sigma).
      - Skewed / Heavy-tailed (|skew| >= 0.5): Uses Tukey IQR far-out fences (Q3 + 3*IQR).
    """
    valid_series = series.dropna()
    # Trim extreme 1% tails to measure robust central shape
    trimmed = valid_series.clip(valid_series.quantile(0.01), valid_series.quantile(0.99))
    skewness = float(trimmed.skew())
    kurtosis = float(trimmed.kurt())

    is_normal = abs(skewness) < SKEW_LIMIT and abs(kurtosis) < KURT_LIMIT

    if is_normal:
        mean_val = float(valid_series.mean())
        std_val = float(valid_series.std())
        lower_fence = mean_val - (Z_LIMIT * std_val)
        upper_fence = mean_val + (Z_LIMIT * std_val)
        method_name = "zscore"
        shape_name = "normal"
    else:
        q25 = float(valid_series.quantile(0.25))
        q75 = float(valid_series.quantile(0.75))
        iqr = q75 - q25
        if iqr == 0:
            iqr = 1e-6
        lower_fence = q25 - (IQR_K * iqr)
        upper_fence = q75 + (IQR_K * iqr)
        method_name = "iqr"
        shape_name = "skewed"

    # If column is strictly non-negative (e.g. price, age), bound lower fence at 0
    if (valid_series >= 0).mean() >= 0.99:
        lower_fence = max(lower_fence, 0.0)

    outlier_mask = (series < lower_fence) | (series > upper_fence)
    return {
        "method": method_name,
        "shape": shape_name,
        "skew": skewness,
        "kurt": kurtosis,
        "lo": lower_fence,
        "hi": upper_fence,
        "mask": outlier_mask
    }


# ---------------------------------------------------------------------------
# 3. LAYER 3: MULTIVARIATE OUTLIERS & THE CANARY CONTEST
# ---------------------------------------------------------------------------
def plant_canaries(df_features: pd.DataFrame, fraction: float = 0.01) -> tuple[pd.DataFrame, set[int]]:
    """
    Plants known corruptions (canaries) by randomly shuffling correlated columns.
    Why: Whichever model (Isolation Forest vs LOF) catches more known canaries wins!
    """
    canary_df = df_features.copy()
    num_canaries = max(5, int(len(df_features) * fraction))
    canary_indices = set(np.random.choice(df_features.index, size=num_canaries, replace=False))

    # Corrupt selected rows by shuffling feature values
    for col in canary_df.columns:
        shuffled_values = canary_df.loc[list(canary_indices), col].sample(frac=1.0).values
        canary_df.loc[list(canary_indices), col] = shuffled_values

    return canary_df, canary_indices


def choose_multivariate_model(train_df: pd.DataFrame, candidate_cols: list[str]) -> tuple[str, str]:
    """
    Runs the Canary Contest:
      1. Small datasets (N < 1000): Recommends LOF for neighborhood stability.
      2. Large datasets: Tests Isolation Forest vs LOF on synthetic canary breaks.
    """
    if len(candidate_cols) < 2:
        return "", "fewer than 2 numeric features"

    # Heuristic for small samples
    if len(train_df) < 1000:
        return "lof", "small dataset: LOF is more stable"

    try:
        sample_df = train_df[candidate_cols].dropna().sample(min(3000, len(train_df)), random_state=42)
        corrupted_df, canary_indices = plant_canaries(sample_df)

        # Scale data robustly for LOF
        scaler = RobustScaler()
        scaled_data = scaler.fit_transform(corrupted_df)

        # 1. Evaluate Isolation Forest
        iso_forest = IsolationForest(n_estimators=100, random_state=42).fit(corrupted_df)
        iso_scores = -iso_forest.score_samples(corrupted_df)
        top_iso_idx = set(pd.Series(iso_scores, index=corrupted_df.index).nlargest(len(canary_indices)).index)
        iso_catch_count = len(top_iso_idx & canary_indices)

        # 2. Evaluate Local Outlier Factor (LOF)
        lof = LocalOutlierFactor(n_neighbors=25)
        lof.fit(scaled_data)
        lof_scores = -lof.negative_outlier_factor_
        top_lof_idx = set(pd.Series(lof_scores, index=corrupted_df.index).nlargest(len(canary_indices)).index)
        lof_catch_count = len(top_lof_idx & canary_indices)

        if iso_catch_count >= lof_catch_count:
            return "iforest", f"Isolation Forest caught {iso_catch_count}/{len(canary_indices)} canaries (LOF caught {lof_catch_count})"
        else:
            return "lof", f"LOF caught {lof_catch_count}/{len(canary_indices)} canaries (IF caught {iso_catch_count})"
    except Exception:
        return "iforest", "default selection (robust on large tables)"


# ---------------------------------------------------------------------------
# 4. APPLY OUTLIER PLAN TO TEST SPLIT
# ---------------------------------------------------------------------------
def apply_outlier_plan(test_df: pd.DataFrame, plan: dict) -> pd.DataFrame:
    """
    Applies the exact train caps and boundaries to the test split.
    """
    test_copy = test_df.copy()

    # Apply univariate clipping fences
    for col, fences in plan.get("univariate_caps", {}).items():
        if col in test_copy.columns:
            test_copy[col] = test_copy[col].clip(lower=fences["lo"], upper=fences["hi"])

    return test_copy


# ---------------------------------------------------------------------------
# 5. MAIN AGENT TOOL: handle_outliers
# ---------------------------------------------------------------------------
@tool
def handle_outliers(path: str) -> str:
    """
    Coordinates the 3-layer outlier pipeline:
      Layer 1: Physical domain rules.
      Layer 2: Shape-adaptive univariate fences (Z-score vs Tukey IQR).
      Layer 3: Multivariate anomaly check (Canary Contest: Isolation Forest vs LOF).
      Layer 4: Test set plan application.
    """
    cfg = None
    exclude_cols = []
    if path.endswith(".json"):
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        train_df = load_raw(cfg["train"])
        test_df = load_raw(cfg["test"])
        target_col = cfg.get("target", "")
        if target_col:
            exclude_cols.append(target_col)
    else:
        train_df = load_raw(path)
        test_df = None

    log_messages = []

    # Step 1: Domain Validity Rules
    print("\n--- STEP 1: DOMAIN RULES (IMPOSSIBLE VALUES) ---")
    train_df, approved_rules = domain_rules_step(train_df, exclude_cols, log_messages)

    # Step 2: Univariate Statistical Outliers
    print("\n--- STEP 2: STATISTICAL UNIVARIATE OUTLIERS ---")
    numeric_candidates = [
        col for col in train_df.select_dtypes("number").columns
        if col not in exclude_cols and not col.endswith("_was_missing") and not col.startswith("is_outlier")
        and train_df[col].nunique() > MAX_DISCRETE_LEVELS and len(train_df[col].dropna()) >= MIN_VALID_ROWS
    ]

    univariate_caps = {}
    rows_to_drop = set()

    for col in numeric_candidates:
        fence_res = compute_univariate_fences(train_df[col])
        flagged_count = int(fence_res["mask"].sum())
        if flagged_count == 0:
            continue

        pct_flagged = flagged_count / len(train_df)
        print(f"\n'{col}': {fence_res['shape']} (skew={fence_res['skew']:.2f}) -> {fence_res['method'].upper()} fences [{fence_res['lo']:.4g}, {fence_res['hi']:.4g}] | {flagged_count} flagged ({pct_flagged:.1%})")

        action = ask_human("Action? k = keep / c = cap to fences / d = drop rows / n = set to NaN:", {"k", "c", "d", "n"})
        if action == "c":
            train_df[col] = train_df[col].clip(lower=fence_res["lo"], upper=fence_res["hi"])
            univariate_caps[col] = {"lo": fence_res["lo"], "hi": fence_res["hi"]}
            log_messages.append(f"Capped {flagged_count} values in '{col}' to [{fence_res['lo']:.4g}, {fence_res['hi']:.4g}]")
        elif action == "d":
            rows_to_drop |= set(train_df.index[fence_res["mask"]])
            log_messages.append(f"Marked {flagged_count} rows in '{col}' for dropping")
        elif action == "n":
            train_df.loc[fence_res["mask"], col] = np.nan
            log_messages.append(f"Set {flagged_count} values in '{col}' to NaN")

    if rows_to_drop:
        train_df = train_df.drop(index=list(rows_to_drop))
        log_messages.append(f"Dropped {len(rows_to_drop)} rows total across univariate checks")

    # Step 3: Multivariate Anomaly Check (Canary Contest)
    print("\n--- STEP 3: MULTIVARIATE ANOMALY CHECK ---")
    multi_model, why_selected = choose_multivariate_model(train_df, numeric_candidates)
    if multi_model:
        print(f"Agent recommendation: {multi_model.upper()} ({why_selected})")
        if ask_human(f"Flag top 1% multivariate anomalies using {multi_model.upper()}? (y/n)", {"y", "n"}) == "y":
            X_clean = train_df[numeric_candidates].dropna()
            num_flagged = max(3, int(len(X_clean) * MULTI_OUTLIER_FRACTION))

            if multi_model == "iforest":
                iso_detector = IsolationForest(n_estimators=150, random_state=42).fit(X_clean)
                scores = -iso_detector.score_samples(X_clean)
                top_anomaly_idx = pd.Series(scores, index=X_clean.index).nlargest(num_flagged).index
            else:
                scaled_X = RobustScaler().fit_transform(X_clean)
                lof_detector = LocalOutlierFactor(n_neighbors=25).fit(scaled_X)
                scores = -lof_detector.negative_outlier_factor_
                top_anomaly_idx = pd.Series(scores, index=X_clean.index).nlargest(num_flagged).index

            flag_column_name = f"is_outlier_{multi_model}"
            train_df[flag_column_name] = train_df.index.isin(top_anomaly_idx).astype(int)
            log_messages.append(f"Flagged {len(top_anomaly_idx)} rows in column '{flag_column_name}'")

            # Ensure holdout test split gets matching anomaly feature column
            if test_df is not None:
                if multi_model == "iforest":
                    test_X = test_df[numeric_candidates].fillna(train_df[numeric_candidates].median())
                    threshold = scores[X_clean.index.isin(top_anomaly_idx)].min() if len(top_anomaly_idx) else 0
                    test_df[flag_column_name] = ((-iso_detector.score_samples(test_X)) >= threshold).astype(int)
                else:
                    test_df[flag_column_name] = 0

    # Build persistent outlier plan
    outlier_plan = {
        "domain_rules": [r.model_dump() for r in approved_rules],
        "univariate_caps": univariate_caps
    }

    # Step 4: Apply Plan to Test Set
    if test_df is not None:
        print("\nApplying train outlier caps to Test set...")
        test_df = apply_outlier_plan(test_df, outlier_plan)

    # Save output files
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(exist_ok=True)
    stem = Path(path).stem.replace("_train", "").replace("_clean", "")

    outliers_train_path = out_dir / f"{stem}_outliers_train.csv"
    outliers_test_path = out_dir / f"{stem}_outliers_test.csv"
    plan_path = out_dir / f"{stem}_outlier_plan.json"
    outliers_config_path = out_dir / f"{stem}_outlier_config.json"

    train_df.to_csv(outliers_train_path, index=False)
    plan_path.write_text(json.dumps(outlier_plan, indent=2), encoding="utf-8")

    if test_df is not None:
        test_df.to_csv(outliers_test_path, index=False)

    if cfg:
        cfg.update({
            "train": str(outliers_train_path),
            "test": str(outliers_test_path),
            "outlier_plan": str(plan_path)
        })
        outliers_config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return (
            f"[STEP 7: OUTLIER_HANDLER]\n" +
            "\n".join(log_messages) +
            f"\nTrain: {outliers_train_path}\nTest: {outliers_test_path}\nPlan: {plan_path}\nConfig: {outliers_config_path}"
        )

    out_csv = save_dataset(train_df, path, "outliers")
    return f"[STEP 7: OUTLIER_HANDLER]\n" + "\n".join(log_messages) + f"\nCleaned file: {out_csv}\nOutlier plan: {plan_path}"

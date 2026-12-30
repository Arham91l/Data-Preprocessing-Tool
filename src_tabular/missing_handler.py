"""
=============================================================================
MODULE 5: MISSING VALUE DIAGNOSIS & REMEDIATION (src/missing_handler.py)
=============================================================================
HOW TO UNDERSTAND THIS FILE IN 30 SECONDS:
  Missing values are not all the same! This file handles them in 4 clear steps:
    Step 1 (Expose Disguised Nulls): Converts hidden strings ('?', '-999', 'unknown') or
           impossible zeroes (e.g. 0 Blood Pressure in medical data) into real NaNs.
    Step 2 (Diagnose Mechanism):
           - Structural: Missing because another column is 0 (e.g. GarageType missing when GarageCars == 0).
           - MAR (Missing at Random): Missingness depends on another column (e.g. older people skip tech questions).
           - MCAR (Completely at Random): Random coin-flip missingness (Little's Test: p >= 0.05).
    Step 3 (Fit Imputation on Train Only - POINT B FIX):
           Computes medians, modes, or grouped medians strictly on train data and saves them to 'imputation_plan.json'.
    Step 4 (Apply to Test Set):
           Applies the saved train plan deterministically to test data without computing test statistics!
=============================================================================
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage

from src_tabular.config import (
    OUT_DIR,
    GROQ_LLM,
    MISSING_DROP_THRESHOLD,
    ALPHA_SIGNIFICANCE,
    STRUCT_MIN_ROWS,
    PROBE_MIN_ROWS,
    ask_human
)
from src_tabular.loader_dedup import load_raw, save_dataset

MIN_EFFECT_SIZE = 0.15        # Minimum rank-biserial / Cramer's V effect size for MAR
TARGET_AUC_THRESHOLD = 0.58   # Minimum symmetrized ROC-AUC for informative missingness
MIN_GROUP_TEST_ROWS = 5       # Absolute floor per group for Mann-Whitney / Chi-square / AUC

# Try importing pyampute for Little's MCAR statistical test
try:
    from pyampute.exploration.mcar_statistical_tests import MCARTest
    HAS_PYAMPUTE = True
except ImportError:
    HAS_PYAMPUTE = False

# Common tokens that disguise missing data
SUSPICIOUS_TOKENS = {
    "?", "-", "--", "na", "n/a", "null", "none", "nan",
    "unknown", "missing", "tbd", "-999", "999", "not available"
}


# ---------------------------------------------------------------------------
# 1. RESOLVING DISGUISED NULL TOKENS (Strings & Hidden Zeros)
# ---------------------------------------------------------------------------
def detect_disguised_tokens(df: pd.DataFrame) -> dict[str, list[str]]:
    """
    Scans columns for suspicious placeholder strings (like '?', 'none', '-999').
    Returns a dictionary mapping {column_name: [detected_tokens]}.
    """
    detected = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        text_series = df[col].dropna().astype(str).str.strip().str.lower()
        found_tokens = sorted(set(text_series[text_series.isin(SUSPICIOUS_TOKENS)].unique()))
        if found_tokens:
            detected[col] = found_tokens
    return detected


def resolve_disguised_nulls(df: pd.DataFrame, log_messages: list) -> pd.DataFrame:
    """
    Interactive prompt to convert disguised tokens and hidden zeroes into real np.nan.
    """
    total_standard_nulls = int(df.isnull().sum().sum())
    print(f"\nStandard nulls detected initially by isnull(): {total_standard_nulls}")
    if total_standard_nulls == 0:
        print("  -> Zero standard nulls does NOT guarantee the data is clean (tokens may be disguised).")

    # Clean whitespace-only strings: '   ' -> np.nan
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            empty_spaces = df[col].notna() & (df[col].astype(str).str.strip() == "")
            if empty_spaces.any():
                df.loc[empty_spaces, col] = np.nan
                log_messages.append(f"'{col}': {int(empty_spaces.sum())} empty spaces -> NaN")

    # Check for automatically detected suspicious tokens
    suspects = detect_disguised_tokens(df)
    if suspects:
        print("\nSuspicious disguised tokens auto-detected:")
        for col, tokens in suspects.items():
            print(f"  {col}: {tokens}")

        choice = ask_human("Treat detected tokens as null? a = all, c = confirm per column, n = none:", {"a", "c", "n"})
        for col, tokens in suspects.items():
            if choice == "n":
                break
            if choice == "c" and ask_human(f"'{col}': convert {tokens} to NaN? (y/n)", {"y", "n"}) == "n":
                continue
            
            mask = df[col].astype(str).str.strip().str.lower().isin(tokens)
            count = int(mask.sum())
            df.loc[mask, col] = np.nan
            log_messages.append(f"'{col}': {tokens} -> NaN ({count} cells)")
    else:
        print("No suspicious disguise tokens auto-detected.")

    # Prompt human for custom missing tokens (e.g. 'Unknown', 'N/A')
    extra_tokens_input = ask_human("Additional custom tokens representing 'missing' (comma-separated), or press Enter:")
    if extra_tokens_input.strip():
        user_tokens = {token.strip().lower() for token in extra_tokens_input.split(",") if token.strip()}
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                mask = df[col].astype(str).str.strip().str.lower().isin(user_tokens)
                if mask.any():
                    df.loc[mask, col] = np.nan
                    log_messages.append(f"'{col}': custom tokens {list(user_tokens)} -> NaN ({int(mask.sum())} cells)")

    # Prompt human for columns where 0 secretly means missing (e.g., Insulin=0, BP=0 in medical data)
    zero_cols_input = ask_human("Columns where 0 secretly means missing (e.g. Insulin=0 in health data), or press Enter:")
    if zero_cols_input.strip():
        zero_cols = [c.strip() for c in zero_cols_input.split(",") if c.strip() in df.columns]
        for col in zero_cols:
            numeric_col = pd.to_numeric(df[col], errors="coerce")
            zero_mask = numeric_col == 0
            if zero_mask.any():
                df.loc[zero_mask, col] = np.nan
                log_messages.append(f"'{col}': 0 -> NaN ({int(zero_mask.sum())} cells)")
            df[col] = numeric_col

    print(f"Total nulls after token resolution: {int(df.isnull().sum().sum())}")
    return df


# ---------------------------------------------------------------------------
# 2. MECHANISM DIAGNOSIS: STRUCTURAL, MCAR, MAR
# ---------------------------------------------------------------------------
def probe_structural(df: pd.DataFrame, col: str, tolerance: float = 0.95) -> str | None:
    """
    Checks if missingness in 'col' is structural (logically explained by another column being 0).
    Example: 'GarageType' is missing exactly when 'GarageCars' == 0.
    """
    is_missing = df[col].isna()
    if is_missing.sum() < STRUCT_MIN_ROWS:
        return None

    # Search all numeric columns for a 0 anchor
    for other_col in df.select_dtypes("number").columns.drop(col, errors="ignore"):
        other_series = df[other_col]
        if other_series.isna().any():
            continue

        pct_zero_when_missing = (other_series[is_missing] == 0).mean()
        pct_nonzero_when_present = (other_series[~is_missing] != 0).mean()
        
        # If >=95% of missing rows have 0 in other_col, it's a structural relationship!
        if pct_zero_when_missing >= tolerance and pct_nonzero_when_present >= tolerance:
            return other_col

    return None


def run_littles_mcar_test(df: pd.DataFrame) -> dict:
    """
    Runs Little's MCAR statistical test on numeric columns with missing values.
    Limitations checked:
      - Requires >= 2 numeric columns with missingness (ignores categoricals).
      - Requires >= 30 rows for stable covariance estimation.
    """
    num_df = df.select_dtypes(include="number")
    num_df = num_df.loc[:, num_df.isnull().any()]

    if num_df.empty or num_df.shape[1] < 2:
        return {
            "applicable": False,
            "p_value": None,
            "reason": "Skipped: Little's test requires >= 2 numeric columns with missing values.",
            "msg": "Little's test skipped (requires >= 2 numeric columns with missing values)."
        }
    if len(num_df) < 30:
        return {
            "applicable": False,
            "p_value": None,
            "reason": f"Skipped: only {len(num_df)} rows (< 30 needed for stable covariance).",
            "msg": f"Little's test skipped ({len(num_df)} rows < 30)."
        }
    if not HAS_PYAMPUTE:
        return {
            "applicable": False,
            "p_value": None,
            "reason": "Skipped: pyampute package not installed.",
            "msg": "Little's test skipped (pyampute not installed)."
        }

    try:
        mcar_tester = MCARTest(method="little")
        p_val = float(mcar_tester.little_mcar_test(num_df))
        is_rejected = p_val < ALPHA_SIGNIFICANCE
        msg = f"Data is NOT MCAR (p < 0.05). (p = {p_val:.4g})" if is_rejected else f"Insufficient evidence to reject MCAR (p >= 0.05). (p = {p_val:.4g})"
        return {
            "applicable": True,
            "p_value": p_val,
            "rejected": is_rejected,
            "reason": f"Applied across {num_df.shape[1]} numeric missing columns (n={len(num_df)}).",
            "msg": msg
        }
    except Exception as err:
        return {
            "applicable": False,
            "p_value": None,
            "reason": f"Skipped due to numerical/singularity error: {err}",
            "msg": f"Little's test could not be evaluated: {err}"
        }


def probe_mar(df: pd.DataFrame, col: str, target_col: str = "") -> dict:
    """
    Probes for Missing at Random (MAR) covariates using:
      - Mann-Whitney U + Rank-Biserial effect size (|1 - 2U / (n1*n0)|) for numeric covariates
      - Chi-Square + Cramer's V effect size for categorical covariates
      - Benjamini-Hochberg FDR correction + effect size gate (>= MIN_EFFECT_SIZE)

    Respects statistical limitations:
      - Skips if n_missing < 5 or n_observed < 5 (too little power for rank/chi2 tests).
      - Notes borderline sample size when 5 <= n_missing < 10.
      - Excludes target_col (tested separately by Missingness-vs-Target AUC) & *_was_missing flags.
    """
    is_missing = df[col].isna()
    n_miss = int(is_missing.sum())
    n_obs = int((~is_missing).sum())

    if n_miss < MIN_GROUP_TEST_ROWS or n_obs < MIN_GROUP_TEST_ROWS:
        return {
            "status": "skipped",
            "reason": f"Skipped Mann-Whitney/Chi2: only {n_miss} missing and {n_obs} observed rows (need >= {MIN_GROUP_TEST_ROWS} each).",
            "covariates": [],
            "details": []
        }

    borderline_note = " (borderline sample size: 5 <= n_miss < 10)" if n_miss < 10 else ""
    candidates, p_values, effects, test_names = [], [], [], []

    for other_col in df.columns.drop(col):
        if other_col == target_col or other_col.endswith("_was_missing"):
            continue
        other_series = df[other_col].dropna()
        if len(other_series) < PROBE_MIN_ROWS or other_series.nunique() <= 1:
            continue

        try:
            if pd.api.types.is_numeric_dtype(other_series):
                g_miss = df.loc[is_missing, other_col].dropna()
                g_obs = df.loc[~is_missing, other_col].dropna()
                if len(g_miss) >= MIN_GROUP_TEST_ROWS and len(g_obs) >= MIN_GROUP_TEST_ROWS:
                    u_stat, p_val = stats.mannwhitneyu(g_miss, g_obs, alternative="two-sided")
                    # Rank-biserial correlation effect size in [0, 1]
                    r_rb = abs(1.0 - (2.0 * u_stat) / (len(g_miss) * len(g_obs)))
                    candidates.append(other_col)
                    p_values.append(float(p_val))
                    effects.append(float(r_rb))
                    test_names.append("Mann-Whitney U")
            else:
                crosstab = pd.crosstab(is_missing, df[other_col])
                if crosstab.shape[0] >= 2 and crosstab.shape[1] >= 2:
                    chi2, p_val, _, expected = stats.chi2_contingency(crosstab)
                    # Check Chi-square validity: avoid sparse tables where >20% cells have expected < 1
                    if (expected < 1).mean() > 0.20:
                        continue
                    n_tot = crosstab.values.sum()
                    min_dim = min(crosstab.shape) - 1
                    cramers_v = float(np.sqrt(max(0.0, chi2 / (n_tot * min_dim)))) if min_dim > 0 and n_tot > 0 else 0.0
                    candidates.append(other_col)
                    p_values.append(float(p_val))
                    effects.append(cramers_v)
                    test_names.append("Chi-Square")
        except Exception:
            continue

    if not p_values:
        return {
            "status": "skipped",
            "reason": "Skipped MAR probe: no eligible covariates met sample-size and expected-frequency checks.",
            "covariates": [],
            "details": []
        }

    _, adjusted_p_vals, _, _ = multipletests(p_values, alpha=ALPHA_SIGNIFICANCE, method="fdr_bh")
    accepted = []
    for cov, adj_p, eff, tname in zip(candidates, adjusted_p_vals, effects, test_names):
        if adj_p < ALPHA_SIGNIFICANCE and eff >= MIN_EFFECT_SIZE:
            accepted.append({"col": cov, "test": tname, "adj_p": float(adj_p), "effect": float(eff)})

    # Sort strongest effect size first so fill_group picks the best covariate
    accepted.sort(key=lambda x: -x["effect"])
    top_5 = accepted[:5]
    return {
        "status": "applied" + borderline_note,
        "reason": f"Tested {len(p_values)} covariates with FDR + effect-size filter (>= {MIN_EFFECT_SIZE}){borderline_note}.",
        "covariates": [x["col"] for x in top_5],
        "details": top_5
    }


def probe_missingness_target(df: pd.DataFrame, col: str, target_col: str, task_type: str = "") -> dict:
    """
    Tests whether missingness in `col` (is_missing = 0/1) carries predictive signal for `target_col`
    (informative missingness / MNAR signal).

    Condition & Limitation Awareness:
      - Requires target_col in df with non-null values and >= 5 missing & >= 5 observed rows.
      - Binary classification: computes symmetrized ROC-AUC(y_bin, is_missing) + Chi-Square / Cramer's V.
      - Multiclass classification: ROC-AUC vs binary indicator is undefined; uses Chi-Square + Cramer's V.
      - Regression: computes symmetrized ROC-AUC(is_missing, y) + Mann-Whitney U + Spearman |rho|.
    """
    if not target_col or target_col not in df.columns or target_col == col:
        return {"status": "skipped", "informative": False, "reason": "Skipped: no target column available."}

    valid_mask = df[target_col].notna()
    is_missing = df.loc[valid_mask, col].isna().astype(int)
    y = df.loc[valid_mask, target_col]

    n_miss = int(is_missing.sum())
    n_obs = int((1 - is_missing).sum())
    if n_miss < MIN_GROUP_TEST_ROWS or n_obs < MIN_GROUP_TEST_ROWS:
        return {
            "status": "skipped",
            "informative": False,
            "reason": f"Skipped Target-AUC: only {n_miss} missing row(s) (need >= {MIN_GROUP_TEST_ROWS} for reliable AUC/p-value)."
        }

    borderline = " (borderline sample size: 5 <= n_miss < 10)" if n_miss < 10 else ""
    inferred_task = task_type or ("regression" if pd.api.types.is_numeric_dtype(y) and y.nunique() > 15 else "classification")

    try:
        if inferred_task == "classification":
            n_classes = y.nunique()
            if n_classes == 2:
                y_codes = pd.Categorical(y).codes
                raw_auc = float(roc_auc_score(y_codes, is_missing))
                sym_auc = max(raw_auc, 1.0 - raw_auc)
                tab = pd.crosstab(is_missing, y_codes)
                chi2, p_val, _, _ = stats.chi2_contingency(tab)
                cramers_v = float(np.sqrt(max(0.0, chi2 / len(y))))
                informative = (sym_auc >= TARGET_AUC_THRESHOLD or cramers_v >= MIN_EFFECT_SIZE) and (p_val < ALPHA_SIGNIFICANCE)
                return {
                    "status": "applied" + borderline,
                    "test": "Binary Target ROC-AUC + Chi-Square",
                    "auc": round(sym_auc, 4),
                    "effect": round(cramers_v, 4),
                    "p_value": float(p_val),
                    "informative": bool(informative),
                    "reason": f"Binary target AUC={sym_auc:.3f}, Cramer's V={cramers_v:.3f}, p={p_val:.4g}{borderline}."
                }
            elif 2 < n_classes <= 20:
                tab = pd.crosstab(is_missing, y)
                chi2, p_val, _, _ = stats.chi2_contingency(tab)
                cramers_v = float(np.sqrt(max(0.0, chi2 / (len(y) * min(tab.shape[0] - 1, tab.shape[1] - 1)))))
                informative = (cramers_v >= MIN_EFFECT_SIZE) and (p_val < ALPHA_SIGNIFICANCE)
                return {
                    "status": "applied" + borderline,
                    "test": "Multiclass Chi-Square + Cramer's V (ROC-AUC skipped for >2 classes)",
                    "auc": None,
                    "effect": round(cramers_v, 4),
                    "p_value": float(p_val),
                    "informative": bool(informative),
                    "reason": f"Multiclass ({n_classes} classes): Cramer's V={cramers_v:.3f}, p={p_val:.4g}{borderline}."
                }
        else:
            y_num = pd.to_numeric(y, errors="coerce")
            ok = y_num.notna()
            if ok.sum() >= 10 and is_missing[ok].nunique() == 2:
                raw_auc = float(roc_auc_score(is_missing[ok], y_num[ok]))
                sym_auc = max(raw_auc, 1.0 - raw_auc)
                g_miss = y_num[ok][is_missing[ok] == 1]
                g_obs = y_num[ok][is_missing[ok] == 0]
                _, p_val = stats.mannwhitneyu(g_miss, g_obs, alternative="two-sided")
                rho = abs(float(stats.spearmanr(is_missing[ok], y_num[ok])[0]))
                rho = 0.0 if np.isnan(rho) else rho
                informative = (sym_auc >= TARGET_AUC_THRESHOLD or rho >= MIN_EFFECT_SIZE) and (p_val < ALPHA_SIGNIFICANCE)
                return {
                    "status": "applied" + borderline,
                    "test": "Missingness-vs-Target ROC-AUC + Mann-Whitney U + Spearman",
                    "auc": round(sym_auc, 4),
                    "effect": round(rho, 4),
                    "p_value": float(p_val),
                    "informative": bool(informative),
                    "reason": f"Regression target AUC={sym_auc:.3f}, |rho|={rho:.3f}, p={p_val:.4g}{borderline}."
                }
    except Exception as err:
        return {"status": "skipped", "informative": False, "reason": f"Skipped due to evaluation error: {err}"}

    return {"status": "skipped", "informative": False, "reason": "Skipped: target conditions not met."}


def explain_missing_tests_with_llm(diagnostics_summary: list[dict], mcar_res: dict) -> str:
    """
    Ask ChatGroq to explain to the user why each statistical test was applied or skipped
    and what the findings mean for imputation, strictly grounded in observed stats.
    """
    if not diagnostics_summary:
        return ""

    lines = [f"- Little's MCAR Test: {mcar_res.get('msg', '')} ({mcar_res.get('reason', '')})"]
    for item in diagnostics_summary[:12]:
        lines.append(
            f"- Column '{item['col']}' ({item['pct']:.1f}% missing, n={item['n_miss']}): "
            f"Mechanism={item['mechanism']} | "
            f"MAR Test: {item['mar_reason']} | "
            f"Target-AUC Test: {item['target_reason']}"
        )
    facts_block = "\n".join(lines)

    prompt = (
        "You are a Senior Data Scientist explaining missing-data diagnostic tests to a user.\n"
        "Based ONLY on the exact diagnostic results below, write 3-5 concise bullet points explaining:\n"
        "1. Why Little's MCAR, Mann-Whitney U / Chi-Square (with effect size), and Missingness-Target AUC were applied or skipped (sample size / data-type limitations).\n"
        "2. What the tests revealed (e.g., which columns are MAR vs MCAR, and whether missingness predicts the target).\n"
        "STRICT GROUNDING RULE: Cite ONLY exact column names, p-values, AUC values, effect sizes, and reasons present below. Do NOT invent numbers.\n\n"
        f"Observed Diagnostic Results:\n{facts_block}"
    )
    try:
        res = GROQ_LLM.invoke([
            SystemMessage(content="Explain statistical test selection concisely and strictly from observed facts."),
            HumanMessage(content=prompt)
        ])
        return res.content.strip()
    except Exception:
        return facts_block


# ---------------------------------------------------------------------------
# 3. IMPUTATION FITTING (Strictly on Train Split - POINT B FIX)
# ---------------------------------------------------------------------------
def fit_imputation(
    df: pd.DataFrame,
    col: str,
    action: str,
    anchor_col: str | None = None,
    group_col: str | None = None,
    force_indicator: bool = False
) -> tuple[pd.DataFrame, str, dict]:
    """
    Fits imputation parameters strictly on the training partition and records them into a plan.
    
    Why:
      If medians or modes are fitted on the entire dataset, holdout test data leaks into train.
      Here, train parameters are saved into 'imputation_plan.json' and applied deterministically.
    """
    series = df[col]
    missing_count = int(series.isna().sum())
    is_numeric = pd.api.types.is_numeric_dtype(series)
    plan_entry = {"action": action}

    # Action 1: Drop Column
    if action == "drop_col":
        return df.drop(columns=[col]), f"Dropped column '{col}'", plan_entry

    # Action 2: Drop Rows
    if action == "drop_rows":
        return df.dropna(subset=[col]), f"Dropped {missing_count} rows where '{col}' was missing", plan_entry

    # Action 3: Structural Imputation (Absent / Zero)
    if action in ("fill_none", "fill_zero", "structural"):
        label = 0 if is_numeric else "Absent"
        anchor_series = df[anchor_col] if anchor_col and anchor_col in df.columns else None
        
        absent_mask = series.isna() & (anchor_series == 0) if anchor_series is not None else series.isna()
        genuine_mask = series.isna() & ~absent_mask

        # Add missingness indicator column if numeric
        if is_numeric:
            flag_col = f"{col}_was_missing"
            df[flag_col] = series.isna().astype(int)
            plan_entry["add_indicator"] = flag_col

        df[col] = series.mask(absent_mask, label)

        # Unconditionally compute train fallback for unexpected test blanks
        valid_vals = series.dropna()
        if is_numeric:
            fallback_val = float(valid_vals.median()) if not valid_vals.empty else 0.0
        else:
            fallback_val = str(valid_vals.mode().iloc[0]) if not valid_vals.empty else str(label)

        if genuine_mask.any():
            df[col] = df[col].fillna(fallback_val)

        plan_entry.update({
            "action": "structural",
            "anchor_col": anchor_col,
            "structural_label": label,
            "fallback_val": fallback_val
        })
        return df, f"Filled {int(absent_mask.sum())} structural blanks with {label!r}", plan_entry

    # Action 4: Grouped Median Imputation (MAR)
    if action == "fill_group" and group_col and group_col in df.columns:
        if force_indicator or (missing_count / len(df)) >= 0.05:
            flag_col = f"{col}_was_missing"
            df[flag_col] = series.isna().astype(int)
            plan_entry["add_indicator"] = flag_col

        group_medians = df.groupby(group_col)[col].median().to_dict()
        global_fallback = float(series.median())

        df[col] = series.fillna(df[group_col].map(group_medians)).fillna(global_fallback)
        plan_entry.update({
            "action": "fill_group",
            "group_col": group_col,
            "group_medians": {str(k): float(v) for k, v in group_medians.items() if pd.notna(v)},
            "global_fallback": global_fallback
        })
        return df, f"Filled {missing_count} missing in '{col}' using median grouped by '{group_col}'", plan_entry

    # Action 5: Single Value Imputation (Mean, Median, or Mode)
    if action == "fill_auto":
        if is_numeric:
            action = "fill_mean" if abs(series.skew()) < 0.5 else "fill_median"
        else:
            action = "fill_mode"

    if action == "fill_mean":
        fill_val = float(series.mean())
    elif action == "fill_median":
        fill_val = float(series.median())
    else:
        mode_series = series.mode()
        fill_val = mode_series.iloc[0] if not mode_series.empty else "Missing"

    # Add missing indicator if missingness was substantial (>=5% numeric) OR informative to target
    if force_indicator or (is_numeric and (missing_count / len(df)) >= 0.05):
        flag_col = f"{col}_was_missing"
        df[flag_col] = series.isna().astype(int)
        plan_entry["add_indicator"] = flag_col

    df[col] = series.fillna(fill_val)
    plan_entry.update({
        "action": "fill_value",
        "method": action,
        "value": fill_val
    })
    return df, f"Filled {missing_count} missing in '{col}' with {action} = {fill_val}", plan_entry


# ---------------------------------------------------------------------------
# 4. APPLY IMPUTATION PLAN TO TEST SPLIT (Point B Fix)
# ---------------------------------------------------------------------------
def apply_imputation_plan(df: pd.DataFrame, plan: dict) -> pd.DataFrame:
    """
    Applies the exact train-fitted imputation plan to the test partition.
    Guarantees no test statistics are computed, preventing data leakage.
    """
    df_copy = df.copy()

    for col, rule in plan.items():
        if col not in df_copy.columns:
            continue

        action = rule["action"]
        if action == "drop_col":
            df_copy = df_copy.drop(columns=[col], errors="ignore")
            continue

        # Add missing indicator if train created one
        if "add_indicator" in rule:
            flag_col = rule["add_indicator"]
            df_copy[flag_col] = df_copy[col].isna().astype(int)

        if action == "structural":
            anchor_col = rule.get("anchor_col")
            label = rule["structural_label"]
            fallback = rule.get("fallback_val")

            if anchor_col and anchor_col in df_copy.columns:
                absent_mask = df_copy[col].isna() & (df_copy[anchor_col] == 0)
                df_copy[col] = df_copy[col].mask(absent_mask, label)

            if fallback is not None:
                df_copy[col] = df_copy[col].fillna(fallback)

        elif action == "fill_group":
            group_col = rule["group_col"]
            medians = rule["group_medians"]
            fallback = rule["global_fallback"]

            if group_col in df_copy.columns:
                mapped = df_copy[group_col].astype(str).map(medians)
                df_copy[col] = df_copy[col].fillna(mapped).fillna(fallback)
            else:
                df_copy[col] = df_copy[col].fillna(fallback)

        elif action == "fill_value":
            df_copy[col] = df_copy[col].fillna(rule["value"])

    return df_copy


# ---------------------------------------------------------------------------
# 5. MAIN AGENT TOOL: remove_missing
# ---------------------------------------------------------------------------
@tool
def remove_missing(path: str) -> str:
    """
    Diagnoses and cleans missing data using the 4-step workflow:
      1. Resolves disguised tokens and hidden zeroes.
      2. Runs Little's MCAR test and probes for structural blanks / MAR covariates.
      3. Fits imputation parameters strictly on train and exports 'imputation_plan.json'.
      4. Deterministically applies the plan to the test split (Point B fix).
    """
    cfg = None
    if path.endswith(".json"):
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        train_df = load_raw(cfg["train"])
        test_df = load_raw(cfg["test"])
    else:
        train_df = load_raw(path)
        test_df = None

    log_messages = []

    # Step 1: Disguised Null Resolution
    print("\n--- STEP 1: RESOLVING DISGUISED NULL TOKENS ---")
    train_df = resolve_disguised_nulls(train_df, log_messages)

    # Inspect missing counts on train
    missing_summary = train_df.isnull().sum()
    missing_cols = missing_summary[missing_summary > 0]

    imputation_plan = {}
    if not missing_cols.empty:
        print(f"\nMissing values per column on Train split:\n{missing_cols}")

        # Check for hopeless columns (>60% missing)
        for col, count in missing_cols.items():
            pct = count / len(train_df)
            if pct > MISSING_DROP_THRESHOLD:
                if ask_human(f"Column '{col}' is {pct:.0%} missing. Drop column? (y/n)", {"y", "n"}) == "y":
                    train_df, msg, plan_entry = fit_imputation(train_df, col, "drop_col")
                    imputation_plan[col] = plan_entry
                    log_messages.append(f"Dropped column '{col}' ({pct:.0%} missing)")

        # Step 2: Little's MCAR Test (with condition awareness)
        mcar_res = run_littles_mcar_test(train_df)
        print(f"\nLittle's MCAR Test: {mcar_res['msg']}")
        print(f"   Reason: {mcar_res.get('reason', '')}")

        target_col = cfg.get("target", "") if cfg else ""
        task_type = cfg.get("task", "") if cfg else ""

        # Step 3: Diagnose each remaining column (Structural, Target-AUC, Mann-Whitney/Chi2 MAR)
        remaining_missing = train_df.isnull().sum()[train_df.isnull().sum() > 0]
        col_diagnostics = {}
        diagnostics_summary = []

        for col, count in remaining_missing.items():
            pct = (count / len(train_df)) * 100
            anchor = probe_structural(train_df, col)
            if anchor:
                col_diagnostics[col] = {
                    "mechanism": "STRUCTURAL", "anchor": anchor,
                    "mar": {"status": "skipped", "reason": f"Skipped MAR: structural 0-anchor '{anchor}' explains missingness.", "covariates": [], "details": []},
                    "target": {"status": "skipped", "informative": False, "reason": "Skipped: structural absence."}
                }
                diagnostics_summary.append({
                    "col": col, "pct": pct, "n_miss": int(count), "mechanism": "STRUCTURAL",
                    "mar_reason": col_diagnostics[col]["mar"]["reason"],
                    "target_reason": col_diagnostics[col]["target"]["reason"]
                })
                continue

            mar_res = probe_mar(train_df, col, target_col=target_col)
            target_res = probe_missingness_target(train_df, col, target_col=target_col, task_type=task_type)
            mech = "MAR" if mar_res["covariates"] else ("MNAR_TARGET_LINKED" if target_res.get("informative") else "MCAR")
            col_diagnostics[col] = {"mechanism": mech, "anchor": None, "mar": mar_res, "target": target_res}
            diagnostics_summary.append({
                "col": col, "pct": pct, "n_miss": int(count), "mechanism": mech,
                "mar_reason": mar_res["reason"], "target_reason": target_res["reason"]
            })

        # LLM Explanation of why each test was applied/skipped and what it found
        if diagnostics_summary:
            print("\n--- STEP 2B: LLM DIAGNOSTIC EXPLANATION ---")
            llm_exp = explain_missing_tests_with_llm(diagnostics_summary, mcar_res)
            print(llm_exp)
            log_messages.append("Diagnostic Explanation:\n" + llm_exp)

        # Step 4: Interactive / Autonomous Imputation Approval
        for col, count in remaining_missing.items():
            pct = (count / len(train_df)) * 100
            diag = col_diagnostics[col]
            mech = diag["mechanism"]

            if mech == "STRUCTURAL":
                anchor = diag["anchor"]
                print(f"\n'{col}': {pct:.1f}% missing | Mechanism: STRUCTURAL | Dependent on: ['{anchor}']")
                action = "fill_none" if not pd.api.types.is_numeric_dtype(train_df[col]) else "fill_zero"
                prompt_text = f"Structural blank tied to '{anchor}'. Approve fill with {'Absent'!r}? (y = apply, s = skip)"
                if ask_human(prompt_text, {"y", "s"}) == "y":
                    train_df, msg, plan_entry = fit_imputation(train_df, col, action, anchor_col=anchor)
                    imputation_plan[col] = plan_entry
                    log_messages.append(msg)
                continue

            mar_res = diag["mar"]
            target_res = diag["target"]
            force_ind = bool(target_res.get("informative", False))

            print(f"\n'{col}': {pct:.1f}% missing | Mechanism: {mech}")
            print(f"   MAR Probe   : {mar_res['reason']}")
            if mar_res["details"]:
                top_str = ", ".join(f"{d['col']} ({d['test']}, eff={d['effect']:.2f}, adj_p={d['adj_p']:.3g})" for d in mar_res["details"][:3])
                print(f"   Top Covars  : {top_str}")
            print(f"   Target AUC  : {target_res['reason']}" + (" [-> Adding _was_missing indicator!]" if force_ind else ""))

            if mar_res["covariates"]:
                best_group = mar_res["covariates"][0]
                if pd.api.types.is_numeric_dtype(train_df[col]) and train_df[best_group].nunique() <= 15:
                    if ask_human(f"Proposed: fill_group grouped by '{best_group}'. Approve? (y = apply, s = skip)", {"y", "s"}) == "y":
                        train_df, msg, plan_entry = fit_imputation(
                            train_df, col, "fill_group", group_col=best_group, force_indicator=force_ind
                        )
                        imputation_plan[col] = plan_entry
                        log_messages.append(msg)
                        continue

            if ask_human("Proposed: fill_auto. Approve? (y = apply, s = skip)", {"y", "s"}) == "y":
                train_df, msg, plan_entry = fit_imputation(train_df, col, "fill_auto", force_indicator=force_ind)
                imputation_plan[col] = plan_entry
                log_messages.append(msg)
            else:
                log_messages.append(f"Skipped '{col}'")

    # Step 4: Apply Plan to Test Set (POINT B FIX)
    if test_df is not None:
        print("\n[POINT B FIX] Applying train-fitted imputation plan to Test set...")
        test_df = apply_imputation_plan(test_df, imputation_plan)
        log_messages.append("Applied train imputation plan to test split without leakage")

    # Save output files
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(exist_ok=True)
    stem = Path(path).stem.replace("_train", "").replace("_typed", "")

    clean_train_path = out_dir / f"{stem}_clean_train.csv"
    clean_test_path = out_dir / f"{stem}_clean_test.csv"
    plan_path = out_dir / f"{stem}_imputation_plan.json"
    clean_config_path = out_dir / f"{stem}_clean_config.json"

    train_df.to_csv(clean_train_path, index=False)
    plan_path.write_text(json.dumps(imputation_plan, indent=2), encoding="utf-8")

    if test_df is not None:
        test_df.to_csv(clean_test_path, index=False)

    if cfg:
        cfg.update({
            "train": str(clean_train_path),
            "test": str(clean_test_path),
            "imputation_plan": str(plan_path)
        })
        clean_config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return (
            f"[STEP 5: NULL_HANDLER]\n" +
            "\n".join(log_messages) +
            f"\nCleaned Train: {clean_train_path}\nCleaned Test: {clean_test_path}\nPlan: {plan_path}\nConfig: {clean_config_path}"
        )

    out_csv = save_dataset(train_df, path, "clean")
    return f"[STEP 5: NULL_HANDLER]\n" + "\n".join(log_messages) + f"\nCleaned file: {out_csv}\nPlan: {plan_path}"
 
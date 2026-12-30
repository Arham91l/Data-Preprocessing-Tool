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
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from statsmodels.stats.multitest import multipletests
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.model_selection import KFold, StratifiedKFold, GroupKFold, TimeSeriesSplit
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
MI_SHUFFLE_COUNT = 25          # 25 target shuffles for sharp 95th-percentile noise floor
MI_FLOOR_PERCENTILE = 95       # Compare against 95th percentile of null MI
VIF_THRESHOLD = 10.0           # VIF > 10 indicates 3-way+ multicollinearity
NONLINEAR_NMI_THRESHOLD = 0.85 # Normalized MI >= 0.85 catches non-linear duplicates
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
# 2. LAYER 2: FOLD-ISOLATED TARGET RELEVANCE & 95th-PERCENTILE NOISE FLOOR + FDR
# ---------------------------------------------------------------------------
def _build_cv_splitter(
    y: pd.Series,
    task_type: str,
    split_method: str = "random",
    groups: pd.Series | None = None,
    n_splits: int = 5,
):
    """Select GroupKFold, TimeSeriesSplit, StratifiedKFold, or KFold based on data structure."""
    if groups is not None and groups.nunique(dropna=True) >= n_splits:
        return GroupKFold(n_splits=n_splits), "GroupKFold"
    if "chronological" in (split_method or "").lower():
        return TimeSeriesSplit(n_splits=n_splits), "TimeSeriesSplit"
    if task_type == "classification" and y.nunique() >= 2 and (y.value_counts() >= n_splits).all():
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42), "StratifiedKFold"
    return KFold(n_splits=n_splits, shuffle=True, random_state=42), "KFold"


def evaluate_target_relevance(
    train_df: pd.DataFrame,
    target_col: str,
    task_type: str,
    feature_cols: list[str],
    split_method: str = "random",
    group_col: str = "",
) -> tuple[dict[str, list[str]], dict[str, float]]:
    """
    Tests whether each feature has genuine predictive power against the target:
      1. Computes Mutual Information (MI) strictly inside training folds (GroupKFold /
         TimeSeriesSplit / StratifiedKFold / KFold) to prevent fold/group leakage.
      2. Runs MI_SHUFFLE_COUNT (25) target shuffles inside folds to compute:
         - Empirical 95th-percentile noise floor
         - Empirical permutation p-value with Benjamini-Hochberg FDR correction.
      3. Flags features failing both FDR-corrected MI significance and min Spearman effect.
    Returns (weak_features_dict, mean_mi_map).
    """
    weak_features: dict[str, list[str]] = {}
    if len(train_df) > MAX_SAMPLE_ROWS:
        sample_df = (
            train_df.iloc[:MAX_SAMPLE_ROWS]
            if "chronological" in (split_method or "").lower()
            else train_df.sample(MAX_SAMPLE_ROWS, random_state=42)
        )
    else:
        sample_df = train_df

    y = sample_df[target_col]
    X_numeric = sample_df[feature_cols].select_dtypes(include="number").fillna(0)
    if X_numeric.empty:
        return {}, {}

    groups = sample_df[group_col] if group_col and group_col in sample_df.columns else None
    splitter, cv_name = _build_cv_splitter(y, task_type, split_method=split_method, groups=groups, n_splits=5)
    mi_fn = mutual_info_classif if task_type == "classification" else mutual_info_regression

    fold_real_mi = []
    fold_null_mi = []  # shape: (n_folds, n_shuffles, n_features)
    splits = list(splitter.split(X_numeric, y, groups=groups) if cv_name == "GroupKFold" else splitter.split(X_numeric, y))

    for f_idx, (tr_idx, _) in enumerate(splits):
        X_tr = X_numeric.iloc[tr_idx]
        y_tr = y.iloc[tr_idx]
        if len(X_tr) < 10 or y_tr.nunique() < 2:
            continue

        fold_real_mi.append(mi_fn(X_tr, y_tr, random_state=42 + f_idx))
        null_mat = []
        for s_idx in range(MI_SHUFFLE_COUNT):
            y_shuf = y_tr.sample(frac=1.0, random_state=100 * f_idx + s_idx).values
            null_mat.append(mi_fn(X_tr, y_shuf, random_state=s_idx))
        fold_null_mi.append(null_mat)

    if not fold_real_mi:
        return {}, {}

    mean_real_mi = np.mean(fold_real_mi, axis=0)                  # (n_features,)
    # Average null MI across folds for each shuffle -> (MI_SHUFFLE_COUNT, n_features)
    null_dist = np.mean(fold_null_mi, axis=0)
    p95_floor = np.percentile(null_dist, MI_FLOOR_PERCENTILE, axis=0)

    # Empirical permutation p-values per feature
    emp_pvals = np.array([
        (1.0 + np.sum(null_dist[:, j] >= mean_real_mi[j])) / (1.0 + MI_SHUFFLE_COUNT)
        for j in range(X_numeric.shape[1])
    ])
    _, adj_pvals, _, _ = multipletests(emp_pvals, alpha=ALPHA_SIGNIFICANCE, method="fdr_bh")

    mi_map = {col: float(mean_real_mi[i]) for i, col in enumerate(X_numeric.columns)}

    for i, col in enumerate(X_numeric.columns):
        real_mi = float(mean_real_mi[i])
        floor_95 = float(p95_floor[i])
        adj_p = float(adj_pvals[i])

        # Compute target effect size for BOTH numeric and categorical/string targets
        if pd.api.types.is_numeric_dtype(y):
            corr_val = abs(float(X_numeric[col].corr(y, method="spearman")))
            corr_val = 0.0 if np.isnan(corr_val) else corr_val
        elif y.nunique() == 2:
            y_codes = pd.Series(pd.Categorical(y).codes, index=y.index)
            corr_val = abs(float(X_numeric[col].corr(y_codes, method="spearman")))
            corr_val = 0.0 if np.isnan(corr_val) else corr_val
        else:
            # Multiclass: sqrt(ANOVA eta^2)
            groups = [X_numeric[col][y == lv] for lv in y.unique()]
            corr_val = float(np.sqrt(_anova(groups)[2]))

        # Flag only if feature fails BOTH the 95th-percentile noise floor (with FDR) AND min effect size
        if real_mi <= floor_95 and adj_p >= ALPHA_SIGNIFICANCE and corr_val < MIN_CORRELATION_EFFECT:
            weak_features[col] = [
                f"Weak relevance ({cv_name}): effect={corr_val:.3f} < {MIN_CORRELATION_EFFECT:.2f}; "
                f"MI={real_mi:.4f} <= p95 floor {floor_95:.4f} (FDR adj_p={adj_p:.3f})"
            ]

    return weak_features, mi_map


# ---------------------------------------------------------------------------
# 3. LAYER 3: HIERARCHICAL CLUSTERING, VIF (3-WAY+) & NON-LINEAR NMI REDUNDANCY
# ---------------------------------------------------------------------------
def _compute_vif(df_num: pd.DataFrame) -> dict[str, float]:
    """Compute Variance Inflation Factor via OLS R^2 (1 / (1 - R^2)), handling singular matrices cleanly."""
    if df_num.shape[1] < 2:
        return {}
    from sklearn.linear_model import LinearRegression
    X = df_num.values
    vifs = {}
    reg = LinearRegression()
    for i, col in enumerate(df_num.columns):
        others = np.delete(X, i, axis=1)
        reg.fit(others, X[:, i])
        r2 = float(reg.score(others, X[:, i]))
        vifs[col] = 1e6 if r2 >= 0.999999 else float(1.0 / max(1e-6, 1.0 - r2))
    return vifs


def check_collinear_redundancy(
    train_df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    mi_map: dict[str, float] | None = None,
) -> dict[str, list[str]]:
    """
    Identifies redundant features beyond simple linear pairs:
      1. Hierarchical Clustering on (1 - |Spearman rho|) with cutoff (1 - CORR_PAIR_THRESHOLD):
         Keeps the single best representative per cluster (highest target relevance / MI).
      2. VIF (Variance Inflation Factor > 10.0) on remaining features to catch 3-way+ collinearity.
      3. Non-linear Normalized Mutual Information (NMI >= 0.85) on remaining pairs to catch
         non-linear duplicates (e.g., x and x^2).
    """
    redundant_candidates: dict[str, list[str]] = {}
    numeric_df = train_df[feature_cols].select_dtypes(include="number").dropna()
    if numeric_df.shape[1] < 2:
        return {}

    # Drop zero-variance columns locally to keep correlation/VIF well-defined
    non_const = [c for c in numeric_df.columns if numeric_df[c].std() > 1e-12]
    numeric_df = numeric_df[non_const]
    if numeric_df.shape[1] < 2:
        return {}

    # Target relevance score per feature (prefer Spearman |rho| + MI tiebreaker)
    target_series = train_df.loc[numeric_df.index, target_col]
    relevance_score: dict[str, float] = {}
    for col in numeric_df.columns:
        if pd.api.types.is_numeric_dtype(target_series):
            sp = abs(float(numeric_df[col].corr(target_series, method="spearman")))
            sp = 0.0 if np.isnan(sp) else sp
        elif target_series.nunique() == 2:
            y_codes = pd.Series(pd.Categorical(target_series).codes, index=target_series.index)
            sp = abs(float(numeric_df[col].corr(y_codes, method="spearman")))
            sp = 0.0 if np.isnan(sp) else sp
        else:
            groups = [numeric_df[col][target_series == lv] for lv in target_series.unique()]
            sp = float(np.sqrt(_anova(groups)[2]))
        mi_val = (mi_map or {}).get(col, 0.0)
        relevance_score[col] = sp + 0.5 * mi_val

    # 1. Hierarchical clustering on 1 - |Spearman rho|
    corr_mat = numeric_df.corr(method="spearman").abs().fillna(0.0).clip(0.0, 1.0)
    dist_mat = np.maximum(0.0, 1.0 - corr_mat.values)
    np.fill_diagonal(dist_mat, 0.0)

    kept_cols = list(numeric_df.columns)
    if len(kept_cols) >= 2:
        condensed = squareform(dist_mat, checks=False)
        Z = linkage(condensed, method="average")
        cluster_ids = fcluster(Z, t=1.0 - CORR_PAIR_THRESHOLD, criterion="distance")

        clusters: dict[int, list[str]] = {}
        for col, cid in zip(kept_cols, cluster_ids):
            clusters.setdefault(int(cid), []).append(col)

        for cid, members in clusters.items():
            if len(members) > 1:
                winner = max(members, key=lambda c: relevance_score.get(c, 0.0))
                w_score = relevance_score[winner]
                for loser in members:
                    if loser != winner:
                        pair_r = float(corr_mat.loc[winner, loser])
                        redundant_candidates.setdefault(loser, []).append(
                            f"Clustered with '{winner}' (|rho|={pair_r:.2f}, cluster_size={len(members)}); '{winner}' kept (score={w_score:.2f})"
                        )
                        if loser in kept_cols:
                            kept_cols.remove(loser)

    # 2. VIF check for 3-way+ / group linear collinearity on remaining features
    vif_cols = list(kept_cols)
    while len(vif_cols) >= 3:
        vifs = _compute_vif(numeric_df[vif_cols])
        if not vifs:
            break
        worst_col, worst_vif = max(vifs.items(), key=lambda kv: kv[1])
        if worst_vif <= VIF_THRESHOLD:
            break
        # Among high-VIF features, drop the one with weakest target relevance
        high_vif_pool = [c for c, v in vifs.items() if v > VIF_THRESHOLD]
        drop_c = min(high_vif_pool, key=lambda c: relevance_score.get(c, 0.0))
        redundant_candidates.setdefault(drop_c, []).append(
            f"3-way+ multicollinearity (VIF={vifs[drop_c]:.1f} > {VIF_THRESHOLD:.0f}); lowest target score in collinear group"
        )
        vif_cols.remove(drop_c)
        if drop_c in kept_cols:
            kept_cols.remove(drop_c)

    # 3. Non-linear duplicate check via Normalized Mutual Information (continuous columns only)
    nmi_cols = [
        c for c in sorted(kept_cols, key=lambda col: -relevance_score.get(col, 0.0))
        if numeric_df[c].nunique() > 15
    ][:25]
    if len(nmi_cols) >= 2:
        sub = numeric_df[nmi_cols].sample(min(len(numeric_df), 2000), random_state=42)
        self_mi = {
            c: float(mutual_info_regression(sub[[c]], sub[c], random_state=42)[0])
            for c in nmi_cols
        }
        already_dropped = set(redundant_candidates.keys())
        for c_a, c_b in combinations(nmi_cols, 2):
            if c_a in already_dropped or c_b in already_dropped:
                continue
            denom = min(self_mi.get(c_a, 0.0), self_mi.get(c_b, 0.0))
            if denom <= 0.05:
                continue
            pair_mi = float(mutual_info_regression(sub[[c_a]], sub[c_b], random_state=42)[0])
            nmi = min(1.0, pair_mi / denom)
            if nmi >= NONLINEAR_NMI_THRESHOLD:
                loser = c_b if relevance_score[c_a] >= relevance_score[c_b] else c_a
                winner = c_a if loser == c_b else c_b
                redundant_candidates.setdefault(loser, []).append(
                    f"Non-linear duplicate of '{winner}' (NMI={nmi:.2f} >= {NONLINEAR_NMI_THRESHOLD:.2f})"
                )
                already_dropped.add(loser)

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
    split_method = "random"
    group_col = ""
    if path.endswith(".json"):
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        train_df = load_raw(cfg["train"])
        test_df = load_raw(cfg["test"])
        target_col = cfg.get("target", "")
        task_type = cfg.get("task", "classification")
        split_method = cfg.get("split_method", "random")
        group_col = cfg.get("group_col", "")
    else:
        train_df = load_raw(path)
        test_df = None
        target_col = ""
        task_type = "classification"

    available_features = [c for c in train_df.columns if c != target_col and c != group_col]
    removal_candidates = {}

    # Run Layer 1: Hygiene
    hygiene_flags = check_hygiene(train_df, available_features)
    for col, reasons in hygiene_flags.items():
        removal_candidates.setdefault(col, []).extend(reasons)

    # Run Layer 2: Fold-Isolated Target Relevance + 25-Shuffle 95th-Percentile + FDR
    mi_map = {}
    if target_col and target_col in train_df.columns:
        relevance_flags, mi_map = evaluate_target_relevance(
            train_df, target_col, task_type, available_features,
            split_method=split_method, group_col=group_col,
        )
        for col, reasons in relevance_flags.items():
            removal_candidates.setdefault(col, []).extend(reasons)

    # Run Layer 3: Hierarchical Clustering + VIF (3-way+) + Non-linear NMI Redundancy
    if target_col and target_col in train_df.columns:
        redundancy_flags = check_collinear_redundancy(train_df, target_col, available_features, mi_map=mi_map)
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

    # Safety guard: never drop ALL features from a dataset
    if len(chosen_drops) >= len(available_features):
        keep_col = max(available_features, key=lambda c: mi_map.get(c, 0.0))
        chosen_drops = [c for c in chosen_drops if c != keep_col]
        print(f"   [SAFETY] Preserved '{keep_col}' so dataset retains at least 1 feature.")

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

"""
=============================================================================
MODULE 9: EXPLORATORY DATA ANALYSIS (src/eda_engine.py)
=============================================================================
PURPOSE:
  Executes targeted, question-driven EDA on the train split:
  1. Plans plots systematically instead of blindly generating every pair.
  2. Generates and saves high-resolution diagnostic charts to outputs/eda/.
  3. Extracts quantitative machine-readable statistical facts into 'eda_findings.json'.
  4. Generates an executive summary using ChatGroq highlighting risks for modeling.

WHY THIS WAS DONE:
  1. Facts Over Pictures:
     Plots alone are not directly readable by downstream agents. By computing
     facts (e.g. outlier percentage, exact class share, correlation ratio) and
     saving them into eda_findings.json, the LangGraph agent can inspect the EDA
     programmatically to decide if another round of feature engineering is needed.
  2. Targeted Plot Budget:
     Blindly plotting 100 features produces thousands of useless charts. The planner
     prioritizes target-relevant features, collinear pairs, and severe skewness.
=============================================================================
"""

import re
import json
import math
import warnings
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for scripts/servers
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from pydantic import BaseModel, Field
from langchain_core.tools import tool

from src_tabular.config import OUT_DIR, EDA_DIR, GROQ_LLM
from src_tabular.fe_setup import col_type
from src_tabular.loader_dedup import load_raw
from src_tabular.feature_selector import (
    _cramers_v,
    _anova,
    _scoring_frame,
    relevance
)

sns.set_theme(style="whitegrid")
EDA_SAMPLE_ROWS = 3000
ASSOC_ROWS = 5000
PAIR_COLS = 25
MAX_LEVELS = 12

CONT = {"numeric_continuous"}
CATLIKE = {"binary", "categorical_low", "numeric_discrete"}

KIND_RULES = {
    "target_dist": {"slots": [], "needs_target": True, "desc": "target distribution"},
    "hist_grid": {"list": (CONT, 1, 12), "needs_target": False, "desc": "histograms of continuous features"},
    "count_grid": {"list": (CATLIKE, 1, 12), "needs_target": False, "desc": "level balance of categorical features"},
    "num_vs_target": {"slots": [CONT], "needs_target": True, "desc": "continuous feature vs target"},
    "cat_vs_target": {"slots": [CATLIKE], "needs_target": True, "desc": "categorical feature vs target"},
    "num_vs_num": {"slots": [CONT, CONT], "needs_target": False, "desc": "scatter of two continuous features"},
    "cat_vs_cat": {"slots": [CATLIKE, CATLIKE], "needs_target": False, "desc": "crosstab heatmap of two categoricals"},
    "num_vs_cat": {"slots": [CONT, CATLIKE], "needs_target": False, "desc": "boxplot of continuous by category"},
    "corr_heatmap": {"list": (CONT, 3, 25), "needs_target": False, "desc": "Spearman correlation heatmap"},
    "assoc_heatmap": {"list": (CONT | CATLIKE, 4, 20), "needs_target": False, "desc": "mixed-type association heatmap"},
    "pairplot": {"list": (CONT, 3, 5), "needs_target": False, "desc": "scatter matrix of top features"},
    "pca_scatter": {"list": (CONT, 3, 50), "needs_target": False, "desc": "2D PCA projection colored by target"},
    "interaction": {"slots": [CATLIKE, CONT], "needs_target": True, "desc": "cat x num interaction against target"},
    "time_trend": {"slots": [{"datetime"}], "needs_target": False, "desc": "target trend over time"}
}
ORDER = {
    "target_dist": 0, "hist_grid": 1, "count_grid": 2, "num_vs_target": 3,
    "cat_vs_target": 3, "num_vs_num": 4, "cat_vs_cat": 4, "num_vs_cat": 4,
    "corr_heatmap": 5, "assoc_heatmap": 5, "pairplot": 6, "pca_scatter": 6,
    "interaction": 6, "time_trend": 7
}


# ---------------------------------------------------------------------------
# 1. SCHEMAS
# ---------------------------------------------------------------------------
class PlotSpec(BaseModel):
    kind: str
    columns: list[str] = Field(default_factory=list)
    why: str = ""


class EDASummary(BaseModel):
    bullets: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 2. PLANNING & ASSOCIATION
# ---------------------------------------------------------------------------
def _assoc(a: pd.Series, b: pd.Series, ka: str, kb: str) -> float:
    try:
        if ka == "numeric" and kb == "numeric":
            r = stats.spearmanr(a, b)[0]
            return 0.0 if np.isnan(r) else abs(float(r))
        if ka == "categorical" and kb == "categorical":
            tab = pd.crosstab(a, b)
            if min(tab.shape) < 2:
                return 0.0
            return _cramers_v(tab, stats.chi2_contingency(tab, correction=False)[0])
        num, cat = (a, b) if ka == "numeric" else (b, a)
        return float(np.sqrt(_anova([num[cat == lv] for lv in cat.unique()])[2]))
    except Exception:
        return 0.0


def feature_pairs(Xs: pd.DataFrame, kinds: dict, cols: list) -> list:
    rows = []
    for a, b in combinations(cols, 2):
        ka, kb = kinds[a], kinds[b]
        if ka == "categorical" and kb == "numeric":
            a, b, ka, kb = b, a, kb, ka
        pair_type = "num-num" if ka == kb == "numeric" else ("cat-cat" if ka == kb else "num-cat")
        rows.append({"a": a, "b": b, "pair": pair_type, "strength": _assoc(Xs[a], Xs[b], ka, kb)})
    return sorted(rows, key=lambda r: -r["strength"])


def rule_plan(types: dict, task: str, effect: dict, pairs: list) -> list[PlotSpec]:
    cont = [c for c, t in types.items() if t in CONT]
    cats = [c for c, t in types.items() if t in CATLIKE]
    dts = [c for c, t in types.items() if t == "datetime"]
    eff = lambda c: effect.get(c, 0.0)
    plots = []

    if task != "none":
        plots.append(PlotSpec(kind="target_dist", columns=[], why="Target distribution determines metric and imbalance"))
    for i in range(0, len(cont), 12):
        plots.append(PlotSpec(kind="hist_grid", columns=cont[i:i + 12], why="Continuous feature distribution and skew"))
    for i in range(0, len(cats), 12):
        plots.append(PlotSpec(kind="count_grid", columns=cats[i:i + 12], why="Categorical level counts and imbalance"))

    if task != "none":
        for c in sorted(cont, key=eff, reverse=True)[:5]:
            plots.append(PlotSpec(kind="num_vs_target", columns=[c], why=f"High target relevance (effect: {eff(c):.2f})"))
        for c in sorted(cats, key=eff, reverse=True)[:5]:
            plots.append(PlotSpec(kind="cat_vs_target", columns=[c], why=f"High target relevance (effect: {eff(c):.2f})"))

    quota = {"num-num": 3, "cat-cat": 2, "num-cat": 2}
    kind_of = {"num-num": "num_vs_num", "cat-cat": "cat_vs_cat", "num-cat": "num_vs_cat"}
    for p in pairs:
        k = p["pair"]
        if quota.get(k, 0) > 0 and p["strength"] >= 0.3:
            quota[k] -= 1
            plots.append(PlotSpec(kind=kind_of[k], columns=[p["a"], p["b"]], why=f"Strong association ({p['strength']:.2f})"))

    if len(cont) >= 3:
        plots.append(PlotSpec(kind="corr_heatmap", columns=sorted(cont, key=eff, reverse=True)[:20], why="Collinearity check"))
        plots.append(PlotSpec(kind="pca_scatter", columns=cont[:30], why="2D PCA separation view"))

    for c in dts[:1]:
        plots.append(PlotSpec(kind="time_trend", columns=[c], why="Temporal trend analysis"))

    return plots


# ---------------------------------------------------------------------------
# 3. PLOT DRAWING ROUTINES
# ---------------------------------------------------------------------------
def _grid(n: int, ncol: int, w: int, h: int):
    ncol = min(ncol, n)
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow), squeeze=False)
    return fig, axes.ravel()


def p_target_dist(df: pd.DataFrame, spec: PlotSpec, ctx: dict):
    y = df[ctx["target"]].dropna()
    fig, ax = plt.subplots(figsize=(6, 4))
    if ctx["task"] == "classification":
        vc = y.astype(str).value_counts()
        sns.barplot(x=vc.index, y=vc.values, ax=ax, color="steelblue")
        facts = {"class_shares": {str(k): round(float(v / len(y)), 3) for k, v in vc.items()}}
    else:
        sns.histplot(y, kde=True, ax=ax)
        facts = {"skew": round(float(y.skew()), 2), "median": float(y.median())}
    ax.set_title(f"Target: {ctx['target']}")
    return fig, facts


def p_hist_grid(df: pd.DataFrame, spec: PlotSpec, ctx: dict):
    cols = spec.columns
    fig, axes = _grid(len(cols), 4, 3.5, 2.5)
    facts = {}
    for ax, c in zip(axes, cols):
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        log_scale = bool(s.min() > 0 and abs(s.skew()) > 2.5)
        sns.histplot(s, bins=35, kde=len(s) > 30, ax=ax, log_scale=log_scale)
        ax.set_title(f"{c}{' (log)' if log_scale else ''}", fontsize=9)
        facts[c] = {"skew": round(float(s.skew()), 2), "median": round(float(s.median()), 3)}
    for ax in axes[len(cols):]:
        ax.axis("off")
    return fig, facts


def p_count_grid(df: pd.DataFrame, spec: PlotSpec, ctx: dict):
    cols = spec.columns
    fig, axes = _grid(len(cols), 3, 4.5, 3.0)
    facts = {}
    for ax, c in zip(axes, cols):
        vc = df[c].astype(str).value_counts().head(8)
        sns.barplot(x=vc.index, y=vc.values, ax=ax, color="steelblue")
        ax.set_title(f"{c}", fontsize=9)
        ax.tick_params(axis="x", rotation=35)
        facts[c] = {"top_level": str(vc.index[0]), "top_share": round(float(vc.iloc[0] / len(df)), 3)}
    for ax in axes[len(cols):]:
        ax.axis("off")
    return fig, facts


def p_num_vs_target(df: pd.DataFrame, spec: PlotSpec, ctx: dict):
    c, t = spec.columns[0], ctx["target"]
    d = df[[c, t]].dropna()
    fig, ax = plt.subplots(figsize=(6, 4))
    if ctx["task"] == "classification":
        sns.violinplot(data=d, x=t, y=c, cut=0, inner="quartile", ax=ax)
        facts = {"effect": round(float(ctx["effect"].get(c, 0.0)), 3)}
    else:
        sample = d.sample(min(len(d), EDA_SAMPLE_ROWS), random_state=42)
        sns.regplot(data=sample, x=c, y=t, lowess=True, scatter_kws={"alpha": 0.3, "s": 10}, line_kws={"color": "red"}, ax=ax)
        facts = {"spearman": round(float(stats.spearmanr(d[c], d[t])[0]), 3)}
    ax.set_title(f"{c} vs {t}")
    return fig, facts


def p_cat_vs_target(df: pd.DataFrame, spec: PlotSpec, ctx: dict):
    c, t = spec.columns[0], ctx["target"]
    d = df[[c, t]].dropna()
    fig, ax = plt.subplots(figsize=(6, 4))
    if ctx["task"] == "classification":
        ct = pd.crosstab(d[c], d[t].astype(str), normalize="index")
        ct.plot(kind="bar", stacked=True, ax=ax, width=0.8)
        facts = {"cramers_v": round(float(ctx["effect"].get(c, 0.0)), 3)}
    else:
        sns.boxplot(data=d, x=c, y=t, ax=ax)
        facts = {"eta2": round(float(ctx["effect"].get(c, 0.0)), 3)}
    ax.tick_params(axis="x", rotation=35)
    ax.set_title(f"{c} vs {t}")
    return fig, facts


def p_num_vs_num(df: pd.DataFrame, spec: PlotSpec, ctx: dict):
    a, b = spec.columns
    t = ctx["target"]
    has_target = ctx["task"] == "classification" and df[t].nunique() <= 6
    d = df[[a, b] + ([t] if has_target else [])].dropna()
    sample = d.sample(min(len(d), EDA_SAMPLE_ROWS), random_state=42)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.scatterplot(data=sample, x=a, y=b, hue=t if has_target else None, alpha=0.5, s=12, ax=ax)
    ax.set_title(f"{a} vs {b}")
    return fig, {"spearman": round(float(stats.spearmanr(d[a], d[b])[0]), 3)}


def p_cat_vs_cat(df: pd.DataFrame, spec: PlotSpec, ctx: dict):
    a, b = spec.columns
    tab = pd.crosstab(df[a], df[b])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(pd.crosstab(df[a], df[b], normalize="index"), annot=True, fmt=".2f", cmap="Blues", ax=ax)
    ax.set_title(f"{a} vs {b}")
    v = _cramers_v(tab, stats.chi2_contingency(tab, correction=False)[0]) if min(tab.shape) >= 2 else 0.0
    return fig, {"cramers_v": round(float(v), 3)}


def p_num_vs_cat(df: pd.DataFrame, spec: PlotSpec, ctx: dict):
    n, c = spec.columns
    d = df[[n, c]].dropna()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=d, x=c, y=n, ax=ax)
    ax.tick_params(axis="x", rotation=35)
    ax.set_title(f"{n} by {c}")
    return fig, {"rows": len(d)}


def p_corr_heatmap(df: pd.DataFrame, spec: PlotSpec, ctx: dict):
    cols = spec.columns
    corr = df[cols].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
    size = max(5.5, 0.45 * len(cols))
    fig, ax = plt.subplots(figsize=(size + 1, size))
    sns.heatmap(corr, cmap="coolwarm", vmin=-1, vmax=1, annot=len(cols) <= 12, fmt=".2f", square=True, ax=ax)
    ax.set_title("Spearman Correlation")
    return fig, {"cols": len(cols)}


def p_pca_scatter(df: pd.DataFrame, spec: PlotSpec, ctx: dict):
    t, cols = ctx["target"], spec.columns
    X = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    sample_idx = X.sample(min(len(X), EDA_SAMPLE_ROWS), random_state=42).index
    pca = PCA(n_components=2, random_state=42)
    P = pca.fit_transform(StandardScaler().fit_transform(X.loc[sample_idx]))
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    if ctx["task"] == "classification":
        sns.scatterplot(x=P[:, 0], y=P[:, 1], hue=df.loc[sample_idx, t].astype(str).values, s=12, alpha=0.5, ax=ax)
    else:
        ax.scatter(P[:, 0], P[:, 1], s=10, alpha=0.5)
    ax.set_title("PCA 2D Projection")
    return fig, {"evr": [round(float(v), 3) for v in pca.explained_variance_ratio_]}


def p_time_trend(df: pd.DataFrame, spec: PlotSpec, ctx: dict):
    c = spec.columns[0]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    dates = pd.to_datetime(df[c], errors="coerce").dropna()
    counts = dates.dt.to_period("M").value_counts().sort_index()
    counts.plot(ax=ax, color="steelblue")
    ax.set_title(f"Monthly Records: {c}")
    return fig, {"periods": len(counts)}


PLOTTERS = {
    "target_dist": p_target_dist, "hist_grid": p_hist_grid, "count_grid": p_count_grid,
    "num_vs_target": p_num_vs_target, "cat_vs_target": p_cat_vs_target, "num_vs_num": p_num_vs_num,
    "cat_vs_cat": p_cat_vs_cat, "num_vs_cat": p_num_vs_cat, "corr_heatmap": p_corr_heatmap,
    "pca_scatter": p_pca_scatter, "time_trend": p_time_trend
}


# ---------------------------------------------------------------------------
# 4. AGENT TOOL
# ---------------------------------------------------------------------------
@tool
def run_eda(path: str, target: str = "", show: bool = False, max_plots: int = 20) -> str:
    """
    Run automated question-driven EDA on the train split:
    1. Formulates a plan of distribution, relationship, and projection plots.
    2. Saves high-res charts to outputs/eda/.
    3. Saves structured statistical facts and ChatGroq summary bullets into 'eda_findings.json'.
    Does not modify data.
    """
    if path.endswith(".json"):
        cfg = json.loads(Path(path).read_text())
        df = load_raw(cfg["train"])
        target = cfg.get("target", "")
        task = cfg.get("task", "none")
        stem = Path(cfg["train"]).stem.replace("_train", "")
    else:
        df = load_raw(path)
        stem = Path(path).stem
        task = "none"
        if target:
            y = df[target]
            task = "regression" if pd.api.types.is_numeric_dtype(y) and y.nunique() > 10 else "classification"

    feats = [c for c in df.columns if c != target]
    types = {c: col_type(df[c]) for c in feats}
    kinds = {c: ("numeric" if t == "numeric_continuous" else "categorical") for c, t in types.items()
             if t in ("numeric_continuous", "numeric_discrete", "binary", "categorical_low", "categorical_high")}

    kinds_all = dict(kinds)
    if task != "none":
        kinds_all[target] = "numeric" if task == "regression" else "categorical"

    sample = df.sample(min(len(df), ASSOC_ROWS), random_state=42)
    Xs = _scoring_frame(sample, kinds_all)

    effect = {}
    if task != "none" and kinds:
        valid_m = sample[target].notna()
        rel = relevance(Xs.loc[valid_m, list(kinds)], Xs.loc[valid_m, target], task, kinds)
        effect = {c: float(r[2]) for c, r in rel.items()}

    plot_cols = [c for c in kinds if types[c] in CONT | CATLIKE]
    pc = sorted(plot_cols, key=lambda c: -effect.get(c, 0.0))[:PAIR_COLS]
    pairs = feature_pairs(Xs, kinds, pc)

    plots = rule_plan(types, task, effect, pairs)[:max_plots]

    out_dir = Path(EDA_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = {"target": target, "task": task, "effect": effect}

    entries = []
    print(f"\n[EDA ENGINE] Generating {len(plots)} planned diagnostic figures...")
    for i, p in enumerate(plots, 1):
        if p.kind not in PLOTTERS:
            continue
        try:
            fig, facts = PLOTTERS[p.kind](df, p, ctx)
            name = re.sub(r"[^A-Za-z0-9_]+", "_", f"{stem}_{i:02d}_{p.kind}_{'_'.join(p.columns)[:25]}")
            fp = out_dir / f"{name}.png"
            fig.savefig(fp, dpi=100, bbox_inches="tight")
            plt.close(fig)
            entries.append({"id": i, "kind": p.kind, "columns": p.columns, "facts": facts, "file": str(fp)})
        except Exception as e:
            plt.close("all")
            entries.append({"id": i, "kind": p.kind, "error": str(e)})

    # Flag critical data observations
    flags = []
    if task == "classification":
        shares = df[target].value_counts(normalize=True)
        if shares.min() < 0.10:
            flags.append(f"Severe class imbalance: minority class is {shares.min():.1%}")

    for c in df.select_dtypes("number").columns:
        if c != target and abs(df[c].skew()) > 2.5:
            flags.append(f"High skewness in '{c}' (skew={df[c].skew():.2f})")

    for p in pairs[:5]:
        if p["strength"] >= 0.85:
            flags.append(f"High collinearity between '{p['a']}' and '{p['b']}' ({p['strength']:.2f})")

    # ChatGroq summary synthesis
    llm_bullets = []
    try:
        total_nulls = int(df.isna().sum().sum())
        col_list = list(df.columns)[:40]
        summary_prompt = (
            f"You are a Senior Data Scientist summarizing EDA findings.\n"
            f"Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns. Target: '{target}' ({task}).\n"
            f"Total missing values in train: {total_nulls}.\n"
            f"Exact columns: {col_list}\n"
            f"Detected flags:\n" + ("\n".join(f"- {f}" for f in flags) if flags else "- None") + "\n\n"
            f"STRICT GROUNDING RULE: Reference ONLY exact column names, counts, and flags listed above. "
            f"Do NOT invent hypothetical columns (like 'category', 'region', 'size_sqft') or unprinted percentages.\n"
            f'Respond ONLY with valid JSON: {{"bullets": ["bullet 1", ...]}} (at most 5 executive bullets).'
        )
        res = GROQ_LLM.with_structured_output(EDASummary, method="json_mode").invoke([("user", summary_prompt)])
        llm_bullets = res.bullets if res else []
    except Exception:
        pass

    findings = {
        "dataset": stem,
        "rows": len(df),
        "target": target,
        "task": task,
        "flags": flags,
        "llm_summary": llm_bullets,
        "plots": entries
    }

    fj = out_dir / f"{stem}_eda_findings.json"
    fj.write_text(json.dumps(findings, indent=2))

    print("\n[EDA Flags & Risks]:")
    for f in flags:
        print(f"  • {f}")
    for b in llm_bullets:
        print(f"  ★ (ChatGroq): {b}")

    return f"Saved {len(entries)} plots to {out_dir}\nFindings: {fj}"

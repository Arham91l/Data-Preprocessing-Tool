# =====================================================================
# IMAGE-4: split (only when the dataset is not already split) + leakage audit
# Needs: ask_human (IMAGE-0 cell)
# =====================================================================
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from langchain_core.tools import tool
from src_image.image_config import OUT_IMG_DIR as OUT, ask_human

SPLITS = ("train", "val", "test")
SPLIT_NAMES = {"train", "training", "val", "valid", "validation", "test", "testing"}
SPLIT_NORM = {"training": "train", "valid": "val", "validation": "val", "testing": "test"}
DEV_WARN = 5.0               # percentage points a class share may differ from its overall share
MIN_EVAL = 20                # smaller validation/test sets get a warning



# ---------- shares ----------
def parse_split(text, default):
    """
    Parse and validate requested train/validation/test proportions.

        Purpose:
            Convert human-entered percentages or fractions into a normalized
            three-way split configuration.

        Args:
            text: User input such as `70/15/15` or `0.7,0.15,0.15`.
            default: Default split tuple used when input is blank.

        Returns:
            (shares, error): validated percentage tuple and no error, or an error
            message when the input is invalid.

        Rules:
            Shares must be non-negative, sum to 100 (or 1 for fractions), include
            a positive training share, and allocate some evaluation data.

        Test:
            Include blank/default, two-way, three-way, fractions, negatives,
            incorrect totals, and malformed text.
    """
    # LOGIC / DESIGN INTUITION:
    # Split proportions are normalized to percentages. A fraction tuple is recognized only when all
    # values lie in [0,1] and sum approximately to 1; the tolerance handles floating-point
    # representation. The sum check enforces a complete partition, and a positive train share plus
    # some evaluation share prevents degenerate configurations.
    t = text.strip()
    if not t:
        return default, None
    try:
        nums = [float(x) for x in re.split(r"[\s/,;:]+", t) if x]
    except ValueError:
        return None, "use numbers like 70/15/15"
    if len(nums) == 2:                                   # train/test
        nums = [nums[0], 0.0, nums[1]]
    if len(nums) != 3:
        return None, "give train/val/test (three numbers) or train/test (two)"
    # WHY: tolerate tiny floating-point rounding error when checking whether fractions sum to 1.
    if all(0 <= x <= 1 for x in nums) and abs(sum(nums) - 1) < 1e-6:
        nums = [x * 100 for x in nums]                   # fractions
    # WHY: percentages must form a complete partition; tolerance avoids rejecting harmless rounding.
    if min(nums) < 0 or abs(sum(nums) - 100) > 0.01:
        return None, f"the shares must be non-negative and add up to 100 (they add up to {sum(nums):g})"
    if nums[0] <= 0:
        return None, "train needs a positive share"
    if nums[1] + nums[2] <= 0:
        return None, "give a validation or a test share"
    return tuple(nums), None


# ---------- existing split ----------
def detect_existing(df):
    """
    Detect usable existing split assignments from metadata or directory names.

        Purpose:
            Preserve an existing train/validation/test partition instead of
            unexpectedly re-splitting a dataset.

        Args:
            df: Image manifest with optional `split_hint` and relative-path columns.

        Returns:
            A normalized split Series when at least two valid splits are present;
            otherwise None.

        Assumptions and risks:
            Explicit split hints take precedence over folder inference. Folder parsing
            assumes the split is the first path component and currently uses `/`;
            normalize path separators and missing values at the input boundary.

        Test:
            Cover aliases, one-split-only data, mixed/unknown folders, and missing hints.
    """
    # LOGIC / DESIGN INTUITION:
    # Explicit split hints take precedence over path inference. Alias mapping creates a canonical
    # vocabulary; `where(isin(...))` masks unknown labels. Requiring at least two distinct non-null
    # splits avoids treating a single-folder dataset as already partitioned.
    if "split_hint" in df.columns and df["split_hint"].notna().any():
        s = df["split_hint"].astype(str).str.lower().map(lambda x: SPLIT_NORM.get(x, x))
    else:
        top = df["rel"].map(lambda r: r.split("/")[0].lower() if "/" in r else "")
        s = top.map(lambda t: SPLIT_NORM.get(t, t) if t in SPLIT_NAMES else None)
    s = s.where(s.isin(SPLITS))
    return s if s.dropna().nunique() >= 2 else None


def audit_leakage(df):
    """
    Find identifiers that occur in more than one assigned dataset split.

        Purpose:
            Detect potential leakage across indivisible units, duplicate clusters,
            user groups, and exact-file hashes.

        Args:
            df: Manifest containing `split` and any available identifier columns.

        Returns:
            Dictionary mapping identifier-column names to values found in multiple splits.

        Assumptions:
            `dup_cluster == -1` denotes an unassigned cluster and is excluded.
            This reports leakage; it does not repair assignments.

        Test:
            Include same key within one split, same key across two/three splits,
            missing keys, and the -1 cluster sentinel.
    """
    # LOGIC / DESIGN INTUITION:
    # For each protected identifier, group rows and count distinct split values. `nunique()>1` means
    # one identifier crosses a split boundary. Excluding the -1 cluster sentinel prevents all
    # unclustered images from being treated as one giant duplicate group.
    d = df[df["split"].isin(SPLITS)]
    out = {}
    for col in ("split_unit", "dup_cluster", "group", "md5"):
        if col not in d.columns:
            continue
        g = d[d[col].notna()]
        if col == "dup_cluster":
            g = g[g[col] != -1]
    # WHY: count distinct split names per key; a count > 1 means the same protected unit crosses splits.
        n = g.groupby(col)["split"].nunique()
        out[col] = n[n > 1].index.tolist()
    return out


def move_crossing(df, rounds=5):
    """
    Repair cross-split identifier conflicts in the manifest by moving rows to a majority split.

        Purpose:
            Keep records sharing a protected key together after an existing split
            has been audited.

        Args:
            df: Mutable manifest with split and group/duplicate identifiers.
            rounds: Maximum number of reconciliation passes.

        Returns:
            Number of row assignments changed.

        Side effects and limitations:
            Mutates `df` in place and does not move physical image files. Sequential
            repairs across multiple key columns can interact; re-audit after completion.
            Ties use the implementation's deterministic preference rule.

        Test:
            Include ties, overlapping group keys, repeated passes, and convergence.
    """
    # LOGIC / DESIGN INTUITION:
    # The majority split is selected for each shared identifier. `max(..., key=...)` compares
    # candidates by (count, train-preference), so the most frequent split wins and train breaks a tie.
    # Repeating passes handles interactions between overlapping identifiers; stopping when no rows
    # change detects convergence.
    moved = 0
    for _ in range(rounds):
        changed = 0
        for col in ("split_unit", "dup_cluster", "group", "md5"):
            if col not in df.columns:
                continue
            d = df[df["split"].isin(SPLITS) & df[col].notna()]
            if col == "dup_cluster":
                d = d[d[col] != -1]
            for _, g in d.groupby(col):
                if g["split"].nunique() > 1:
                    vc = g["split"].value_counts()
    # WHY: choose the most frequent split; the second key prefers train if counts tie.
                    maj = max(vc.index, key=lambda s: (vc[s], s == "train"))
                    idx = g.index[g["split"] != maj]
                    df.loc[idx, "split"] = maj
                    changed += len(idx)
        moved += changed
        if not changed:
            break
    return moved


# ---------- computing a split ----------
def class_matrix(df, task):
    """
    Build an image-by-class/target matrix used by the split-balancing algorithm.

        Purpose:
            Represent each image's class contribution (or binned regression target)
            and include a size column for approximate split-size balancing.

        Args:
            df: Manifest rows to be split.
            task: Dataset task controlling how labels/targets are encoded.

        Returns:
            Numeric DataFrame whose rows correspond to images and columns to class
            or target bins plus `__n`.

        Assumptions:
            Multi-label values use the expected separator. Regression binning can
            produce fewer than five bins when values are duplicated.

        Test:
            Cover single-label, multi-label, regression, missing labels, and empty data.
    """
    # LOGIC / DESIGN INTUITION:
    # The matrix encodes each image's class membership as numeric indicators. For regression, quantile
    # bins approximate the target distribution; `duplicates='drop'` avoids impossible duplicate bin
    # edges when target values repeat. The `__n` column lets the balancing objective also track total
    # image counts.
    if task == "regression" and "target" in df.columns:
        b = pd.qcut(pd.to_numeric(df["target"], errors="coerce"), 5, duplicates="drop").astype(str)
        M = pd.get_dummies(b).astype(float)
    elif task in ("classification", "multilabel", "detection", "segmentation") and "label" in df.columns:
        lab = df["label"].where(df["label"].notna() & (df["label"].astype(str) != ""), "(none)").astype(str)
        M = lab.str.get_dummies(sep="|").astype(float)
    else:
        M = pd.DataFrame(index=df.index)
    M["__n"] = 1.0
    return M


def assign_groups(V, ratios, seed):
    """
    Assign indivisible groups to train/validation/test using a seeded greedy balancing objective.

        Purpose:
            Balance class counts and overall sample counts while ensuring all images
            belonging to one group remain in the same split.

        Args:
            V: Unit-by-class count matrix.
            ratios: Three split proportions in train/validation/test order.
            seed: Random seed used for tie-breaking.

        Returns:
            Series mapping each unit to split index 0 (train), 1 (val), or 2 (test).

        Algorithm:
            Processes large/rare-class groups first and chooses the split with the
            smallest incremental normalized squared deviation from target counts.

        Limitations:
            Greedy assignment is heuristic; indivisible large groups can prevent
            exact ratios or class coverage. Verify non-empty splits and rare classes.

        Test:
            Check reproducibility, zero-ratio splits, one group, highly imbalanced
            classes, and groups larger than a target split.
    """
    # LOGIC / DESIGN INTUITION:
    # The objective compares current split counts with target counts. `np.outer(ratios, totals)` forms
    # desired counts per split and class; dividing squared errors by `max(target,1)` prevents division
    # by zero for absent/zero-share classes. Rarity weighting prioritizes groups carrying scarce
    # classes. Greedy assignment is a practical heuristic, not a globally optimal solver.
    rng = np.random.default_rng(seed)
    X = V.values.astype(float)
    G, C = X.shape
    totals = X.sum(axis=0)
    # MATH: desired[s,c] = ratios[s] * totals[c], giving each split's target count for each class.
    T = np.outer(ratios, totals)                          # target counts per split x class
    # WHY: denominator floor of 1 prevents division by zero for a class with zero target count.
    denom = np.maximum(T, 1.0)
    cur = np.zeros((3, C))
    # MATH: each group's class counts are divided by global class totals; rare-class membership gets more weight.
    rarity = (X / np.maximum(totals, 1.0)).sum(axis=1)    # share of the dataset a unit carries, weighted to rare classes
    order = np.lexsort((rng.random(G), -rarity))          # big / rare units first, random tie-break
    out = np.full(G, -1)
    for g in order:
        best, best_s = None, None
        for s in range(3):
            if ratios[s] <= 0:
                continue
            new = cur[s] + X[g]
            cost = (((new - T[s]) / denom[s]) ** 2).sum() - (((cur[s] - T[s]) / denom[s]) ** 2).sum()
            if best is None or cost < best - 1e-12:
                best, best_s = cost, s
        out[g] = best_s
        cur[best_s] += X[g]
    return pd.Series(out, index=V.index)


def assign_time(df, unit, ratios):
    """
    Assign indivisible groups chronologically according to their earliest observed order.

        Purpose:
            Prevent future observations from leaking into earlier training data.

        Args:
            df: Manifest with group identifiers and optional `order` values.
            unit: Column/Series identifying indivisible groups.
            ratios: Train/validation/test proportions.

        Returns:
            Series mapping each group to split index 0, 1, or 2.

        Assumptions and limitations:
            If no usable order column exists, row index is used as a fallback.
            Group sizes can make achieved ratios approximate; confirm that the
            fallback ordering is genuinely chronological before relying on it.

        Test:
            Include tied timestamps, missing order values, large groups, and zero shares.
    """
    # LOGIC / DESIGN INTUITION:
    # Groups are ordered by their earliest timestamp/order so later observations cannot be assigned
    # before earlier ones. Cumulative group-size fractions determine split boundaries; indivisible
    # groups make the final ratios approximate rather than exact.
    if "order" in df.columns and df["order"].notna().any():
    # WHY: use each group's earliest timestamp/order as its chronological position; groups remain indivisible.
        key = df.groupby(unit)["order"].min()
    else:
        key = df.reset_index().groupby(df[unit].values)["index"].min()
    sizes = df.groupby(unit).size().reindex(key.sort_values(kind="stable").index)
    frac = sizes / sizes.sum()
    # MATH: cumulative group-size fractions locate each group's starting position in the ordered dataset.
    start = frac.cumsum() - frac
    s = np.where(start < ratios[0] - 1e-9, 0, np.where(start < ratios[0] + ratios[1] - 1e-9, 1, 2))
    return pd.Series(s, index=sizes.index)


# ---------- reporting ----------
def split_table(df):
    """
    Summarize image counts, percentages, and group counts for each split.

        Purpose:
            Provide a compact report for checking whether the computed or existing
            split has the expected size.

        Args:
            df: Manifest containing split and split-unit columns.

        Returns:
            DataFrame indexed by train/val/test with image counts, percentage shares,
            and distinct group counts.

        Test:
            Include empty splits, no valid split rows, and missing group identifiers.
    """
    # LOGIC / DESIGN INTUITION:
    # Counts are reindexed to the canonical split order so missing splits appear as zero.
    # `max(total,1)` prevents division by zero when computing percentages for an empty dataset.
    d = df[df["split"].isin(SPLITS)]
    t = pd.DataFrame({"images": d["split"].value_counts().reindex(SPLITS).fillna(0).astype(int)})
    # WHY: use at least 1 as denominator so an empty manifest yields 0% rather than a ZeroDivisionError.
    t["share_%"] = (t["images"] / max(t["images"].sum(), 1) * 100).round(1)
    t["groups"] = d.groupby("split")["split_unit"].nunique().reindex(SPLITS).fillna(0).astype(int)
    return t


def class_table(df, task):
    """
    Summarize target or class distribution separately for each split.

        Purpose:
            Check whether classification labels or regression targets are represented
            sensibly across train, validation, and test.

        Args:
            df: Split manifest.
            task: Dataset task.

        Returns:
            Regression summary statistics or a class-by-split count table; None when
            the task/manifest does not support this report.

        Assumptions:
            Multi-label strings use the configured delimiter. Missing labels are
            represented according to the implementation's policy.
    """
    # LOGIC / DESIGN INTUITION:
    # The output is a split-wise class count table or regression summary. Exploding multi-label lists
    # gives one row per image-label pair, so each image contributes to every label it contains.
    d = df[df["split"].isin(SPLITS)]
    if task == "regression" and "target" in d.columns:
        return d.assign(target=pd.to_numeric(d["target"], errors="coerce")).groupby("split")["target"] \
            .agg(["count", "mean", "std"]).reindex(SPLITS).round(3)
    if task in ("classification", "multilabel", "detection", "segmentation") and "label" in d.columns:
        lab = d["label"].where(d["label"].notna() & (d["label"].astype(str) != ""), "(none)").astype(str).str.split("|")
        e = d.assign(_l=lab).explode("_l")
        return pd.crosstab(e["_l"], e["split"]).reindex(columns=list(SPLITS), fill_value=0)
    return None


def class_deviation(ct):
    """
    Measure the largest per-class share deviation from the overall class share.

        Purpose:
            Identify classes whose distribution differs substantially between splits.

        Args:
            ct: Class-by-split count table.

        Returns:
            Dictionary of classes whose maximum absolute percentage-point deviation
            exceeds the configured warning threshold.

        Interpretation:
            This is a diagnostic warning, not proof that the split is unusable.
    """
    # LOGIC / DESIGN INTUITION:
    # Each split's class counts are divided by that split's total to obtain within-split proportions.
    # The overall class share is the reference; absolute differences are converted to percentage
    # points, and the maximum across splits identifies the worst deviation.
    if ct is None or "count" in ct.columns:
        return {}
    # MATH: divide each class count by that split's total to compare proportions, not raw counts.
    share = ct.div(ct.sum(axis=0).replace(0, np.nan), axis=1)
    # MATH: overall class prevalence is the reference distribution across the entire dataset.
    overall = ct.sum(axis=1) / max(ct.values.sum(), 1)
    # MATH: absolute percentage-point gap from overall share; max across splits finds the worst imbalance.
    dev = share.sub(overall, axis=0).abs().max(axis=1) * 100
    return dev[dev > DEV_WARN].round(1).to_dict()


def plot_split_classes(ct, fname, show):
    """
    Plot class proportions across train, validation, and test.

        Purpose:
            Make class imbalance and missing-class patterns visually reviewable.

        Args:
            ct: Class-by-split table.
            fname: Output image path.
            show: Whether to display the figure.

        Returns:
            No data result; saves and optionally displays a plot.

        Limitations:
            Very large class vocabularies and regression summaries are intentionally
            omitted by the current plotting guard.
    """
    # LOGIC / DESIGN INTUITION:
    # Within each split, counts are converted to percentages before plotting, so splits of different
    # sizes can be compared fairly. The bar offsets place train/validation/test bars side by side for
    # each class.
    if ct is None or "count" in ct.columns or len(ct) > 25:
        return
    share = ct.div(ct.sum(axis=0).replace(0, np.nan), axis=1).fillna(0) * 100
    # WHY: reserve at least 6 inches and add width as classes increase so labels/bars remain readable.
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(share)), 4))
    idx, wd = np.arange(len(share)), 0.27
    for k, s in enumerate(SPLITS):
        ax.bar(idx + (k - 1) * wd, share[s].values, wd, label=s)
    ax.set_xticks(idx)
    ax.set_xticklabels([str(c)[:14] for c in share.index], rotation=45, ha="right")
    ax.set_ylabel("share of the split (%)")
    ax.set_title("class distribution per split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fname, dpi=100)
    if show:
        plt.show()
    plt.close(fig)


# =====================================================================
# THE TOOL
# =====================================================================
@tool
def image_split(config_path: str, seed: int = 42, show: bool = True) -> str:
    """
    Preserve or create train/validation/test splits and produce a leakage/reporting audit.

        Purpose:
            Orchestrate split detection, user confirmation, group-aware or
            chronological assignment, leakage checks, distribution reports, and
            manifest/config persistence.

        Args:
            config_path: Configuration from the previous image stage.
            seed: Random seed for reproducible greedy assignment.
            show: Whether to display class-distribution plots.

        Returns:
            Status text with split manifest, report, split-list, and configuration paths.

        Side effects:
            May prompt the operator, mutate the in-memory manifest, write split files,
            and update the stage configuration. `move_crossing` changes manifest
            assignments only; it does not move image files.

        Engineering checks:
            Confirm that groups/near-duplicates stay together, time order is respected,
            class coverage is acceptable, split ratios are feasible, and reruns are
            reproducible. Audit leakage after any repair or resplit.
    """
    # LOGIC / DESIGN INTUITION:
    # This orchestrates existing-split detection or new split assignment, group/time constraints,
    # leakage repair/audit, distribution reporting, and persistence. Re-audit after any repair because
    # moving one group can create a conflict in another identifier column.
    cfg = json.loads(Path(config_path).read_text())
    df = pd.read_csv(cfg["manifest"], keep_default_na=False, na_values=[""])
    task = cfg["task"]
    stem = Path(cfg["manifest"]).stem
    for suf in ("_manifest_labeled", "_manifest_quality", "_manifest_clean", "_manifest"):
        stem = stem.replace(suf, "")
    store = OUT / stem / "split"
    store.mkdir(parents=True, exist_ok=True)

    if "target" in df.columns:
        df["target"] = pd.to_numeric(df["target"], errors="coerce")
    hl = (df["has_label"].astype(str).str.lower().isin(["true", "1"]) if "has_label" in df.columns
          else pd.Series(True, index=df.index))
    labelled = pd.Series(True, index=df.index) if task == "unlabeled" else hl
    if "split_group" in df.columns and df["split_group"].notna().any():
        unit = df["split_group"]
    elif "group" in df.columns and df["group"].notna().any():
        unit = df["group"]
    else:
        unit = pd.Series(np.nan, index=df.index)
    df["split_unit"] = unit.astype(object).where(unit.notna(), "u_" + df["rel"].astype(str)).astype(str)
    print(f"\n{len(df)} images, {int(labelled.sum())} usable, {df['split_unit'].nunique()} indivisible units "
          f"(near-duplicate clusters and your groups).")

    # ---- already split? ----
    keep, source, moved = False, "computed", 0
    ex = detect_existing(df)
    if ex is not None:
        print(f"The dataset already has split folders: {ex.value_counts().to_dict()}. No new split is needed.")
        keep = True
        if cfg.get("existing_split") == "resplit":
            keep = ask_human("You chose to re-split earlier, but split folders exist. k = keep the existing split / "
                             "r = re-split. Choose:", {"k", "r"}) == "k"
        if keep:
            df["split"] = ex
            df.loc[~labelled, "split"] = "unlabeled"
            un = df["split"].isna()
            if un.any():
                a = ask_human(f"Images outside any split folder: {int(un.sum())}. t = add them to train / x = exclude "
                              f"them. Choose:", {"t", "x"})
                df.loc[un, "split"] = "train" if a == "t" else "excluded"
            n_cross = {k: len(v) for k, v in audit_leakage(df).items() if v}
            if n_cross:
                a = ask_human(f"Leakage across the existing split: {n_cross} (keys that appear in more than one "
                              f"split). k = keep as is / m = move the crossing images to the split holding most of each "
                              f"cluster or group (manifest only, files stay) / r = re-split everything. Choose:",
                              {"k", "m", "r"})
                if a == "m":
                    moved = move_crossing(df)
                    print(f"   moved {moved} image(s) in the manifest.")
                elif a == "r":
                    keep = False
            source = "existing"

    # ---- compute a split ----
    shares = None
    if not keep:
        source = "computed"
        vp, tp = float(cfg.get("val_pct", 15)), float(cfg.get("test_pct", 15))
        default = (100 - vp - tp, vp, tp)
        while True:
            txt = ask_human(f"Split shares as train/val/test in percent (e.g. 70/15/15; val or test may be 0). "
                            f"Enter = {default[0]:g}/{default[1]:g}/{default[2]:g}:")
            shares, err = parse_split(txt, default)
            if err:
                print("   " + err)
                continue
            break
        ratios = [x / 100 for x in shares]
        work = df[labelled]
        if cfg.get("time_ordered"):
            a = assign_time(work, "split_unit", ratios)
            print("   rows are ordered in time: chronological split by group order (no class balancing).")
        else:
            V = class_matrix(work, task).groupby(work["split_unit"]).sum()
            a = assign_groups(V, ratios, seed)
        df["split"] = None
        df.loc[work.index, "split"] = work["split_unit"].map(a).map(dict(enumerate(SPLITS)))
        df.loc[~labelled, "split"] = "unlabeled"
    df["split_source"] = source

    # ---- report ----
    tab = split_table(df)
    print("\nSPLIT")
    print(tab.to_string())
    if int((df["split"] == "unlabeled").sum()):
        print(f"unlabeled (not in any split): {int((df['split'] == 'unlabeled').sum())}")
    ct = class_table(df, task)
    if ct is not None:
        print("\nCLASSES PER SPLIT")
        print(ct.to_string())
    warns = []
    if shares is not None:
        for s, want in zip(SPLITS, shares):
            got = float(tab.loc[s, "share_%"])
            if want > 0 and abs(got - want) > DEV_WARN:
                warns.append(f"{s} got {got:.1f}% instead of {want:g}% (large units)")
    for s in ("val", "test"):
        n_s = int(tab.loc[s, "images"])
        if 0 < n_s < MIN_EVAL:
            warns.append(f"{s} has only {n_s} images")
    dev = class_deviation(ct)
    if dev:
        warns.append(f"class share differs by more than {DEV_WARN:g} points from the overall share: {dev}")
    if ct is not None and "count" not in ct.columns:
        for s in SPLITS:
            if tab.loc[s, "images"] > 0:
                missing = ct.index[ct[s] == 0].tolist()
                if missing:
                    warns.append(f"classes missing from {s}: {missing[:8]}")
    for w_ in warns:
        print("   WARNING: " + w_)
    aud = {k: len(v) for k, v in audit_leakage(df).items()}
    print(f"leakage audit (keys appearing in more than one split): {aud}")
    plot_split_classes(ct, store / "classes_per_split.png", show)

    # ---- save ----
    mp, cp = OUT / f"{stem}_manifest_split.csv", OUT / f"{stem}_image4_config.json"
    df.to_csv(mp, index=False)
    col = "clean_path" if "clean_path" in df.columns else "path"
    for s in SPLITS:
        (store / f"{s}.txt").write_text("\n".join(df.loc[df["split"] == s, col].astype(str)) + "\n")
    report = {"source": source, "seed": seed, "shares": list(shares) if shares else None,
              "counts": tab["images"].to_dict(), "groups": tab["groups"].to_dict(),
              "class_counts": ct.to_dict() if ct is not None else None, "leakage_audit": aud,
              "moved_images": moved, "warnings": warns, "time_ordered": bool(cfg.get("time_ordered"))}
    rp = store / "split_report.json"
    default_json = lambda o: o.item() if hasattr(o, "item") else str(o)
    rp.write_text(json.dumps(report, indent=2, default=default_json))
    cfg.update({"manifest": str(mp), "stage": "image4", "split_source": source, "split_counts": report["counts"],
                "split_report": str(rp)})
    cp.write_text(json.dumps(cfg, indent=2, default=default_json))
    return (f"split ({source}): " + ", ".join(f"{s} {int(tab.loc[s, 'images'])}" for s in SPLITS) +
            f"; leakage keys {sum(aud.values())}\nManifest: {mp}\nReport: {rp}\nLists: {store}\nConfig: {cp}")
# =====================================================================
# IMAGE-2: measure quality, record the class distribution, set thresholds, show samples, remove bad images
# Needs: ask_human (IMAGE-0 cell). Install: pillow, scipy, matplotlib
# =====================================================================
import json
import math
import warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from scipy.ndimage import laplace, convolve
from langchain_core.tools import tool
from src_image.image_config import OUT_IMG_DIR as OUT, ask_human, USER_QUALITY_THRESHOLDS

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = lambda x, **k: x

QSIDE = 512                  # images are measured at most this large (never upscaled)
FENCE_K = 3.0                # Tukey far-out fences
MIN_CLASS = 10
MAX_METRIC_FRAC = 0.10       # a metric flagging more than 10% is probably "how this dataset is"
CLASS_LOSS_WARN = 0.30       # a class losing more than 30% needs a second confirmation
CONFOUND_ETA2 = 0.14         # quality metric separating classes (large effect)
SHEET_N = 6
NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)

SPECS = {
    "brightness":  dict(col="gray_mean", log=False, lo=True, hi=True, abs_lo=8.0, abs_hi=247.0, gap=12.0,
                        what="too dark / too bright"),
    "contrast":    dict(col="gray_std", log=False, lo=True, hi=False, abs_lo=4.0, gap=4.0, what="flat / washed-out"),
    "blur":        dict(col="lap_var", log=True, lo=True, hi=False, gap=0.5, what="out of focus"),
    "noise":       dict(col="noise", log=True, lo=False, hi=True, gap=0.5, what="very noisy"),
    "size":        dict(col="min_side", log=True, lo=True, hi=False, abs_lo=32.0, gap=0.3, what="tiny image"),
    "entropy":     dict(col="entropy", log=False, lo=True, hi=False, abs_lo=2.0, gap=0.5,
                        what="almost no information (blank)"),
    "dark_clip":   dict(col="dark_frac", fence=False, abs_hi=0.95, what="almost all pixels black"),
    "bright_clip": dict(col="bright_frac", fence=False, abs_hi=0.95, what="almost all pixels white"),
}
EDIT_KEYS = {"brightness_min": ("brightness", "lo"), "brightness_max": ("brightness", "hi"),
             "contrast_min": ("contrast", "lo"), "blur_min": ("blur", "lo"), "noise_max": ("noise", "hi"),
             "size_min": ("size", "lo"), "entropy_min": ("entropy", "lo"),
             "dark_clip_max": ("dark_clip", "hi"), "bright_clip_max": ("bright_clip", "hi")}



# Apply log1p to a metric when its distribution is skewed.
def _tf(v, log):
    """
    Apply the configured forward transform to a metric value.

        Purpose:
            Make highly skewed positive metrics more suitable for robust thresholding.

        Args:
            v: Numeric value or Series.
            log: Whether to apply log1p.

        Returns:
            log1p(v) when enabled, otherwise the original value.

        Assumptions:
            log1p requires values greater than -1; callers must validate metric domains.
    """
    # LOGIC / DESIGN INTUITION:
    # A transfer function maps pixel intensities into a comparable numeric scale. If values are
    # converted to [0,1], thresholds must be interpreted on that scale; mixing 0–255 and 0–1 is a
    # common source of bugs.
    return np.log1p(v) if log else v


# Reverse the log1p transform so a threshold returns to the original metric scale.
def _inv(t, log):
    """
    Convert a transformed metric value back to its original scale.

        Purpose:
            Express learned thresholds in the units users recognize.

        Args:
            t: Transformed numeric threshold.
            log: Whether the forward transform used log1p.

        Returns:
            expm1(t) when enabled, otherwise the numeric value as a float.
    """
    # LOGIC / DESIGN INTUITION:
    # An inverse transform restores values to the original scale after normalization. The stored
    # parameters must come from the same fitted transformation used during preprocessing.
    return float(np.expm1(t)) if log else float(t)


# ---------- measuring one image ----------
# Convert an image into a grayscale NumPy array for numerical measurements.
def _to_gray(im):
    """
    Convert a Pillow image to a grayscale numeric array.

        Purpose:
            Standardize image input for brightness, contrast, blur, and noise metrics.

        Args:
            im: Pillow image, including supported high-bit-depth modes.

        Returns:
            Grayscale array with the range/normalization used by this module.

        Risks:
            Constant-valued images and unusual image modes require explicit handling.
    """
    # LOGIC / DESIGN INTUITION:
    # Converting to grayscale creates one intensity value per pixel, which makes intensity statistics
    # comparable across images. It removes chromatic information, so it should not be used for color-
    # dependent quality checks.
    if im.mode in ("I", "F") or im.mode.startswith("I;"):
        a = np.asarray(im, dtype=np.float64)
        lo, hi = a.min(), a.max()
        return (a - lo) / (hi - lo) * 255 if hi > lo else np.zeros_like(a)
    return np.asarray(im.convert("L"), dtype=np.float64)


# Calculate quality measurements for one image and return them as a dictionary.
def quality_one(path):
    """
    Measure quality metrics for one image.

        Purpose:
            Produce the per-image measurements consumed by thresholding and quality review.

        Args:
            path: Image file path.

        Returns:
            A dictionary of quality metrics plus a success/failure indicator.

        Failure handling:
            Decode and metric failures should be recorded per image so one bad file
            does not terminate the dataset job.

        Test:
            Cover sharp/blurred, bright/dark, noisy/clean, grayscale/color, tiny,
            constant, and corrupt images.
    """
    # LOGIC / DESIGN INTUITION:
    # Each quality metric summarizes one aspect of an image. Metrics are proxies, not ground truth:
    # for example, Laplacian variance approximates sharpness but can also be high for textured images.
    out = {"q_ok": False}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with Image.open(path) as im:
                im.load()
                im = ImageOps.exif_transpose(im)
                w, h = im.size
    # WHY: use the longest side to decide whether resizing is needed; this preserves aspect ratio while bounding computation.
                if max(w, h) > QSIDE:
                    im = ImageOps.contain(im, (QSIDE, QSIDE))
                a = _to_gray(im)
                chroma = 0.0
                if im.mode not in ("I", "F", "L", "1") and not im.mode.startswith("I;"):
                    c = np.asarray(im.convert("RGB"), dtype=np.float64)
                    chroma = float((np.abs(c[..., 0] - c[..., 1]).mean() + np.abs(c[..., 1] - c[..., 2]).mean()) / 2)
        H, W = a.shape
        p1, p99 = np.percentile(a, [1, 99])
        hist = np.bincount(np.clip(a, 0, 255).astype(np.uint8).ravel(), minlength=256).astype(np.float64)
        p = hist[hist > 0] / hist.sum()
        noise = 0.0
        if H > 2 and W > 2:                              # Immerkaer's fast noise estimate
            conv = convolve(a, NOISE_KERNEL, mode="constant")[1:-1, 1:-1]
            noise = float(np.sqrt(np.pi / 2) * np.abs(conv).sum() / (6.0 * (W - 2) * (H - 2)))
        lap_var = float(laplace(a).var())
        out.update(q_ok=True, gray_mean=float(a.mean()), gray_std=float(a.std()), p1=float(p1), p99=float(p99),
                   dark_frac=float((a < 20).mean()), bright_frac=float((a > 235).mean()), lap_var=lap_var,
                   blur_rel=lap_var / (float(a.var()) + 1.0), noise=noise, entropy=float(-(p * np.log2(p)).sum()),
                   chroma=chroma, min_side=int(min(w, h)), megapixels=w * h / 1e6)
    except Exception as e:
        out["q_error"] = f"{type(e).__name__}: {str(e)[:80]}"
    return out


# ---------- thresholds from the dataset itself ----------
# Calculate lower and upper quality limits from the observed metric distribution.
def thresholds_for(values, spec):
    """
    Derive lower and upper quality thresholds from observed metric values.

        Purpose:
            Estimate dataset-specific quality fences instead of hard-coding one
            universal cutoff for every image collection.

        Args:
            values: Series of metric values.
            spec: Metric configuration, including transform and fence parameters.

        Returns:
            Dictionary containing lower/upper thresholds, or no thresholds when
            the sample is too small or unsuitable.

        Assumptions:
            Thresholds are statistical review signals, not proof that an image is bad.
            Inspect distribution shape and class/domain effects before removing data.

        Test:
            Include small samples, missing values, skewed distributions, and constants.
    """
    # LOGIC / DESIGN INTUITION:
    # Robust thresholds based on quantiles or median/MAD are less sensitive to extreme values than
    # mean/standard deviation. Any threshold must be inspected by class because a naturally dark or
    # low-texture class can look like an outlier.
    v = values.dropna()
    lo = hi = None
    if len(v) < 20:
        return {"lo": None, "hi": None}
    if spec.get("fence", True):
        log = spec.get("log", False)
        t = _tf(v, log)
        q1, med, q3 = t.quantile([0.25, 0.5, 0.75])
        iqr, gap = q3 - q1, spec.get("gap", 0.0)
        if spec.get("lo"):
    # MATH: q1 - k*IQR is a Tukey lower fence; med-gap adds a minimum separation from the median. min() chooses the more permissive lower cutoff in transformed space.
            lo = _inv(min(q1 - FENCE_K * iqr, med - gap), log)
        if spec.get("hi"):
    # MATH: q3 + k*IQR is a Tukey upper fence; med+gap prevents a threshold too close to the median. max() chooses the more permissive upper cutoff.
            hi = _inv(max(q3 + FENCE_K * iqr, med + gap), log)
    q1r, q3r = v.quantile(0.25), v.quantile(0.75)        # absolute guards count only when outside the bulk
    a_lo, a_hi = spec.get("abs_lo"), spec.get("abs_hi")
    if a_lo is not None and a_lo < q1r:
    # WHY: max() combines the statistical lower fence with an absolute domain floor; the stricter (higher) lower bound wins.
        lo = a_lo if lo is None else max(lo, a_lo)
    if a_hi is not None and a_hi > q3r:
    # WHY: min() combines the statistical upper fence with an absolute domain ceiling; the stricter (lower) upper bound wins.
        hi = a_hi if hi is None else min(hi, a_hi)
    return {"lo": lo, "hi": hi}


# Create one Boolean flag column per quality metric.
def flag_matrix(df, thr):
    """
    Apply learned metric thresholds to each image and create Boolean flags.

        Purpose:
            Separate threshold estimation from per-row flagging so the same thresholds
            can be inspected and reused consistently.

        Args:
            df: Image-quality DataFrame.
            thr: Per-metric lower/upper threshold configuration.

        Returns:
            Boolean DataFrame aligned to `df.index`, with one flag per metric.

        Test:
            Verify exact-boundary values, missing metrics, and metrics with no thresholds.
    """
    # LOGIC / DESIGN INTUITION:
    # A Boolean flag matrix preserves which metric triggered each warning. Keeping separate flags is
    # more explainable than collapsing all quality signals into one unexplained score.
    F = pd.DataFrame(index=df.index)
    for m, s in SPECS.items():
        v, t = df[s["col"]], thr.get(m, {})
        f = pd.Series(False, index=df.index)
        if t.get("lo") is not None:
            f |= v < t["lo"]
        if t.get("hi") is not None:
            f |= v > t["hi"]
        F[m] = f.fillna(False)
    return F


# Calculate quality flags using class-specific limits when enough examples exist.
def flags_by_class(df, min_n=30):
    """
    Flag image-quality outliers using class-specific thresholds where sample sizes allow.

        Purpose:
            Reduce bias from naturally different image-quality distributions across classes.

        Args:
            df: Quality DataFrame with class and metric columns.
            min_n: Minimum class sample size required for class-specific threshold estimation.

        Returns:
            Boolean flag matrix and/or thresholds as produced by the implementation.

        Assumptions:
            Small classes fall back to global thresholds. This is a heuristic; class
            labels and group structure must be trustworthy.

        Test:
            Include large and small classes, missing labels, and a class with constant metrics.
    """
    # LOGIC / DESIGN INTUITION:
    # Computing flags within each class helps distinguish globally poor images from legitimate class-
    # specific visual characteristics. Small classes need caution because their estimates are noisy.
    glob = {m: thresholds_for(df[s["col"]], s) for m, s in SPECS.items()}
    F = pd.DataFrame(False, index=df.index, columns=list(SPECS))
    for lab, g in df.groupby("label", dropna=False):
        thr = {m: (thresholds_for(g[s["col"]], s) if len(g) >= min_n else glob[m]) for m, s in SPECS.items()}
        F.loc[g.index] = flag_matrix(g, thr)
    return F, glob


# Calculate a relative quality score to help sort images for inspection.
def quality_score(df):
    """
    Calculate a relative image-quality score from robust metric deviations.

        Purpose:
            Rank images for human inspection; this score is not itself a deletion rule.

        Args:
            df: DataFrame containing image-quality metrics.

        Returns:
            A score aligned with the input rows; more negative values indicate worse
            relative quality under the configured metrics.

        Important:
            A ranking score is not a calibrated probability and should not be used
            as the sole basis for removing images.
    """
    # LOGIC / DESIGN INTUITION:
    # A combined score summarizes multiple quality signals, but it is a ranking aid rather than a
    # universal measure of image usefulness. Normalize metric scales before combining them so one
    # large-unit metric does not dominate.
    zs = []
    for m, s in SPECS.items():
        if s.get("fence", True) is False:
            continue
        t = _tf(df[s["col"]], s.get("log", False))
        med = t.median()
    # MATH: MAD is median(|x - median(x)|); 1.4826 makes it comparable to standard deviation for normally distributed data.
        mad = (t - med).abs().median() * 1.4826
        z = (t - med) / (mad if mad > 0 else (t.std() or 1.0))
        z = -z.abs() if (s.get("lo") and s.get("hi")) else (-z if s.get("hi") else z)
        zs.append(z)
    return pd.concat(zs, axis=1).min(axis=1)


# Display each metric's thresholds, flagged count, and warning percentage.
def print_flag_table(df, F, thr, per_class=False):
    """
    Print a human-readable summary of quality flags and thresholds.

        Purpose:
            Make the number of flagged images and the applied fences reviewable.

        Args:
            df: Image-quality records.
            F: Boolean metric flag matrix.
            thr: Thresholds used to create the flags.
            per_class: Whether to include class-level detail.

        Returns:
            No data result; writes a report to standard output.

        Test:
            Check empty flags, missing thresholds, and class-imbalanced datasets.
    """
    # LOGIC / DESIGN INTUITION:
    # The table makes thresholds and flag counts inspectable. Reporting denominators alongside
    # percentages prevents a small number of flagged images from being misinterpreted.
    print(f"\n{'metric':12s}{'catches':34s}{'lower limit':>12s}{'upper limit':>12s}{'flagged':>16s}")
    for m, s in SPECS.items():
        t = thr[m]
        lo = "-" if t["lo"] is None else f"{t['lo']:.4g}"
        hi = "-" if t["hi"] is None else f"{t['hi']:.4g}"
        print(f"{m:12s}{s['what']:34s}{lo:>12s}{hi:>12s}{int(F[m].sum()):>9d} ({F[m].mean():.1%})")
        if F[m].mean() > MAX_METRIC_FRAC:
            print(f"   WARNING: {F[m].mean():.0%} flagged by {m}. That is probably how this dataset looks, not bad "
                  f"images. Check the sample sheet before removing.")
    anyf = F.any(axis=1)
    print(f"images flagged by at least one metric: {int(anyf.sum())} ({anyf.mean():.1%})" +
          ("  [global limits shown; per-class limits were applied]" if per_class else ""))


# ---------- class distribution ----------
# Count labels for supported image tasks, including multilabel values.
def class_counts(df, task):
    """
    Count image labels according to the selected task.

        Purpose:
            Establish a baseline class distribution for quality and split reports.

        Args:
            df: Image manifest.
            task: Selected learning task.

        Returns:
            Class counts, or None when class counts are not applicable/available.

        Assumptions:
            Multi-label strings use the separator expected by the manifest schema.
    """
    # LOGIC / DESIGN INTUITION:
    # Class counts reveal imbalance and support later checks on whether quality filtering
    # disproportionately removes a class.
    if task in ("classification", "multilabel", "detection", "segmentation") and "label" in df.columns \
            and df["label"].notna().any():
        return df["label"].dropna().astype(str).str.split("|").explode().value_counts()
    return None


# Calculate eta-squared to measure how much a metric varies between classes.
def eta2(values, labels):
    """
    Calculate eta-squared effect size for differences between label groups.

        Purpose:
            Quantify how much variance in a numeric metric is associated with class
            membership, supporting class-aware quality analysis.

        Args:
            values: Numeric metric values.
            labels: Corresponding class labels.

        Returns:
            Eta-squared value, or NaN when there is insufficient valid group data.

        Interpretation:
            This is an association/effect-size measure, not proof that class causes
            the metric difference.

        Test:
            Use equal-mean groups, separated groups, missing data, and small groups.
    """
    # LOGIC / DESIGN INTUITION:
    # Eta-squared measures the fraction of total variation associated with between-group differences:
    # eta² = SS_between / SS_total. Values near zero indicate little separation; larger values
    # indicate stronger class association, not causation.
    g = pd.DataFrame({"v": values, "l": labels}).dropna()
    g = g[g.groupby("l")["v"].transform("size") >= 5]
    if g["l"].nunique() < 2:
        return np.nan
    grand = g["v"].mean()
    ssb = g.groupby("l")["v"].agg(lambda s: len(s) * (s.mean() - grand) ** 2).sum()
    sst = ((g["v"] - grand) ** 2).sum()
    return float(ssb / sst) if sst > 0 else np.nan


# Plot class counts before and after filtering.
def plot_classes(before, after, fname, show):
    """
    Plot class counts before and after the quality-filtering decision.

        Purpose:
            Show whether proposed filtering changes the dataset's class balance.

        Args:
            before: Class counts before filtering.
            after: Optional class counts after filtering.
            fname: Output image path.
            show: Whether to display the plot.

        Returns:
            No data result; saves and optionally displays a plot.
    """
    # LOGIC / DESIGN INTUITION:
    # The plot compares class-level distributions visually. Visual review can reveal class imbalance
    # or metric differences that a single aggregate statistic hides.
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(before)), 4))
    idx = np.arange(len(before))
    ax.bar(idx - 0.2, before.values, 0.4, label="before", color="steelblue")
    if after is not None:
        ax.bar(idx + 0.2, after.reindex(before.index).fillna(0).values, 0.4, label="after", color="seagreen")
    ax.set_xticks(idx)
    ax.set_xticklabels([str(c)[:14] for c in before.index], rotation=45, ha="right")
    ax.set_title("class distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fname, dpi=100)
    if show:
        plt.show()
    plt.close(fig)


# Plot metric histograms and their threshold boundaries.
def plot_distributions(df, thr, fname, show):
    """
    Plot metric distributions and their estimated quality thresholds.

        Purpose:
            Let a reviewer inspect whether statistical fences are reasonable for
            the observed image-quality distributions.

        Args:
            df: Quality measurements.
            thr: Metric thresholds.
            fname: Output plot path.
            show: Whether to display the figure.

        Returns:
            No data result; saves and optionally displays plots.
    """
    # LOGIC / DESIGN INTUITION:
    # Distribution plots show skew, tails, multimodality, and possible threshold effects. A mean alone
    # cannot describe these shapes.
    ms = [m for m, s in SPECS.items() if s.get("fence", True) is not False]
    ncol = 3
    fig, axes = plt.subplots(math.ceil(len(ms) / ncol), ncol, figsize=(4.2 * ncol, 3 * math.ceil(len(ms) / ncol)),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, m in zip(axes.ravel(), ms):
        s, log = SPECS[m], SPECS[m].get("log", False)
        ax.axis("on")
        ax.hist(_tf(df[s["col"]].dropna(), log), bins=40, color="steelblue")
        for side in ("lo", "hi"):
            if thr[m].get(side) is not None:
                ax.axvline(_tf(thr[m][side], log), color="crimson", ls="--")
        ax.set_title(f"{m} ({s['col']}{', log1p' if log else ''})", fontsize=9)
    fig.tight_layout()
    fig.savefig(fname, dpi=100)
    if show:
        plt.show()
    plt.close(fig)


# ---------- sample sheets ----------
# Load and resize an image thumbnail for a contact sheet.
def load_thumb(path, side=160):
    """
    Load and resize an image thumbnail for review sheets.

        Purpose:
            Reduce memory and rendering cost when displaying many images together.

        Args:
            path: Image path.
            side: Maximum thumbnail side length.

        Returns:
            Thumbnail image in the format expected by the contact-sheet functions.

        Failure modes:
            Corrupt images and unsupported modes should be surfaced or represented
            consistently rather than silently mistaken for valid thumbnails.
    """
    # LOGIC / DESIGN INTUITION:
    # Only a bounded thumbnail is loaded for review, avoiding unnecessary memory use while preserving
    # the original file for any later action.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with Image.open(path) as im:
            im.load()
            im = ImageOps.exif_transpose(im)
            if im.mode in ("I", "F") or im.mode.startswith("I;"):
                im = Image.fromarray(np.clip(_to_gray(im), 0, 255).astype(np.uint8), "L")
            elif im.mode not in ("L", "RGB"):
                im = im.convert("RGB")
            im.thumbnail((side, side))
            return im.copy()


# Display a grid of image thumbnails with captions.
def contact_sheet(rows, fname, title, ncols=SHEET_N, show=True):
    """
    Render a contact sheet from selected image records.

        Purpose:
            Give reviewers a compact view of representative, suspicious, or flagged images.

        Args:
            rows: Image records to display.
            fname: Destination image path.
            title: Sheet title.
            ncols: Number of columns.
            show: Whether to display the sheet interactively.

        Returns:
            No data result; saves and optionally displays a contact sheet.

        Test:
            Include empty input, fewer images than columns, and thumbnail failures.
    """
    # LOGIC / DESIGN INTUITION:
    # A contact sheet provides a fast human scan of many images. Sampling is for review efficiency; it
    # should not be mistaken for a statistically representative audit unless the sampling method
    # supports that claim.
    if not rows:
        return
    nrows = math.ceil(len(rows) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.2, nrows * 2.5), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (path, cap, color) in zip(axes.ravel(), rows):
        try:
            im = load_thumb(path)
            ax.imshow(im, cmap="gray" if im.mode == "L" else None, vmin=0, vmax=255 if im.mode == "L" else None)
        except Exception:
            cap = "unreadable"
        ax.set_title(cap, fontsize=7, color=color)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(fname, dpi=100)
    if show:
        plt.show()
    plt.close(fig)


# Select representative random examples for visual inspection.
def sheet_random(df, task, fname, show):
    """
    Select and display a reproducible sample of images for visual review.

        Purpose:
            Provide a baseline sample so reviewers can assess the dataset beyond
            only looking at algorithmically flagged images.

        Args:
            df: Image manifest and quality data.
            task: Dataset task, which may affect sampling strategy.
            fname: Contact-sheet output path.
            show: Whether to display the sheet.

        Returns:
            No data result; creates a review sheet.

        Assumptions:
            The fixed random seed makes sampling reproducible; confirm class coverage
            and behaviour for very small classes.
    """
    # LOGIC / DESIGN INTUITION:
    # Random sampling reduces selection bias compared with choosing only the first files. A fixed seed
    # makes the sample reproducible.
    rng, rows = np.random.default_rng(0), []
    if task == "classification" and df["label"].notna().any():
        for lab in df["label"].value_counts().index[:8]:
            g = df[df["label"] == lab]
    # WHY: sample at most SHEET_N rows and never request more samples than the class contains; replace=False avoids repeats.
            for i in rng.choice(g.index, min(SHEET_N, len(g)), replace=False):
                rows.append((df.at[i, "clean_path"], f"{lab}\n{df.at[i, 'width']}x{df.at[i, 'height']}", "black"))
    else:
    # WHY: cap the review sample at 24 while remaining valid for datasets smaller than 24; sampling without replacement avoids duplicate previews.
        for i in rng.choice(df.index, min(24, len(df)), replace=False):
            rows.append((df.at[i, "clean_path"], f"{df.at[i, 'width']}x{df.at[i, 'height']}", "black"))
    contact_sheet(rows, fname, "random samples" + (" per class" if task == "classification" else ""), show=show)


# Calculate each image's distance from the configured lower/upper limits.
def margins(v, t):
    """
    Calculate each metric value's signed distance from its nearest threshold.

        Purpose:
            Rank values by how far they are inside or outside the acceptable interval.

        Args:
            v: Metric Series.
            t: Dictionary containing optional lower and upper limits.

        Returns:
            Series of signed margins; negative values indicate a threshold violation.

        Test:
            Check lower-only, upper-only, two-sided, no-threshold, and missing-value cases.
    """
    # LOGIC / DESIGN INTUITION:
    # Margins are derived from robust distribution summaries so thresholds are not dominated by a few
    # extreme observations. Check the exact units and transform before interpreting the result.
    m = pd.Series(np.inf, index=v.index)
    if t.get("lo") is not None:
    # WHY: keep the smaller distance to the lower threshold; this measures the nearest safety margin rather than adding margins.
        m = np.minimum(m, v - t["lo"])
    if t.get("hi") is not None:
    # WHY: compare the current margin with distance to the upper threshold; the minimum is the closest boundary.
        m = np.minimum(m, t["hi"] - v)
    return m


# Show the most extreme and borderline images for one metric.
def sheet_metric(df, thr, m, fname, show):
    """
    Create a contact sheet of images with the most extreme values for one quality metric.

        Purpose:
            Help a human judge whether a statistical metric is identifying genuinely
            poor images or merely unusual but valid examples.

        Args:
            df: Image-quality records.
            thr: Threshold configuration.
            m: Metric key.
            fname: Output sheet path.
            show: Whether to display the sheet.

        Returns:
            No data result; saves and optionally displays a metric review sheet.
    """
    # LOGIC / DESIGN INTUITION:
    # Images are ordered or sampled using a metric to make extreme cases visible to the reviewer. This
    # is a triage aid, not an automatic decision that an image is invalid.
    s, col = SPECS[m], SPECS[m]["col"]
    mg = margins(df[col], thr[m])
    flagged = mg < 0
    worst = list(mg[flagged].nsmallest(4).index)
    bflag = [i for i in mg[flagged].sort_values(ascending=False).head(4).index if i not in worst]
    bkeep = list(mg[~flagged & mg.notna()].nsmallest(4).index)
    rows = [(df.at[i, "clean_path"], f"WORST\n{m}={df.at[i, col]:.3g}", "crimson") for i in worst]
    rows += [(df.at[i, "clean_path"], f"BORDER flagged\n{m}={df.at[i, col]:.3g}", "darkorange") for i in bflag]
    rows += [(df.at[i, "clean_path"], f"BORDER kept\n{m}={df.at[i, col]:.3g}", "seagreen") for i in bkeep]
    contact_sheet(rows, fname, f"{m}: {s['what']} (red = worst, orange/green = on each side of the limit)", show=show)


# =====================================================================
# THE TOOL
# =====================================================================
@tool
# Run quality measurement, threshold selection, visual review, and filtering decisions.
def image_quality(config_path: str, workers: int = 8, fences: str = "global", show: bool = True) -> str:
    """
    Run image-quality profiling, threshold estimation, human review, and filtering decisions.

        Purpose:
            Orchestrate per-image quality measurement, global or class-aware fences,
            distribution reports, representative contact sheets, and the operator's
            keep/remove/flag decision.

        Args:
            config_path: Configuration from the image-cleaning stage.
            workers: Number of workers used for metric extraction.
            fences: Threshold strategy, such as global or class-aware.
            show: Whether to display review plots and contact sheets.

        Returns:
            Status text with the quality manifest, reports, and updated configuration.

        Side effects:
            Reads images and manifests, writes metrics/reports, and may update image
            status based on an explicit human decision.

        Engineering checks:
            Thresholds are dataset-dependent heuristics. Inspect false positives,
            class effects, small-sample fallbacks, reproducibility, and whether
            filtering changes class balance before accepting removals.
    """
    # LOGIC / DESIGN INTUITION:
    # This orchestrates metric calculation, threshold selection, human review, and quality filtering.
    # Track class loss and preserve a before/after audit so quality cleaning does not silently change
    # the target distribution.
    cfg = json.loads(Path(config_path).read_text())
    df = pd.read_csv(cfg["manifest"], keep_default_na=False, na_values=[""])
    task, n0 = cfg["task"], len(df)
    stem = Path(cfg["manifest"]).stem
    for suf in ("_manifest_clean", "_manifest"):
        stem = stem.replace(suf, "")
    sdir = OUT / stem / "sheets"
    sdir.mkdir(parents=True, exist_ok=True)

    # ---- 1. measure ----
    src = df["clean_path"] if "clean_path" in df.columns else df["path"]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        q = pd.DataFrame(list(tqdm(ex.map(quality_one, src.tolist()), total=n0, desc="measuring quality")))
    df = pd.concat([df.drop(columns=[c for c in q.columns if c in df.columns]).reset_index(drop=True), q], axis=1)
    if "clean_path" not in df.columns:
        df["clean_path"] = df["path"]
    bad = ~df["q_ok"].astype(bool)
    if bad.any():
        print(f"   {int(bad.sum())} image(s) could not be measured and were dropped: "
              f"{df.loc[bad, 'rel'].head(5).tolist()}")
    df = df[~bad].drop(columns=["q_ok"] + (["q_error"] if "q_error" in df.columns else [])).reset_index(drop=True)
    if {"bytes", "width", "height"} <= set(df.columns):
        df["bpp"] = df["bytes"] * 8 / (df["width"] * df["height"])

    # ---- 2. parameters and class distribution ----
    rec = ["gray_mean", "gray_std", "lap_var", "noise", "entropy", "min_side", "dark_frac", "bright_frac",
           "chroma", "megapixels"]
    print("\nIMAGE PARAMETERS")
    print(df[rec].describe(percentiles=[0.05, 0.5, 0.95]).round(2).T[["min", "5%", "50%", "95%", "max"]])
    if "mode" in df.columns:
        print(f"modes {df['mode'].value_counts().to_dict()} | distinct sizes "
              f"{df[['width', 'height']].drop_duplicates().shape[0]} | gray images stored as RGB: "
              f"{int(((df['chroma'] < 2) & (df.get('mode', '') == 'RGB')).sum())}")
    counts = class_counts(df, task)
    if counts is not None:
        print(f"\nCLASS DISTRIBUTION ({len(counts)} classes): {counts.head(12).to_dict()}" +
              (" ..." if len(counts) > 12 else ""))
        print(f"imbalance ratio (largest / smallest): {counts.max() / counts.min():.1f}")
        small = counts[counts < MIN_CLASS]
        if len(small):
            print(f"   WARNING: classes under {MIN_CLASS} images: {small.to_dict()}")
    elif task == "regression" and "target" in df.columns:
        print(f"\nTARGET: {df['target'].describe().round(3).to_dict()}")

    # ---- 3. thresholds and flags ----
    per_class = fences == "per_class" and task == "classification" and df["label"].notna().any()
    if per_class:
        F, thr = flags_by_class(df)
    else:
        thr = {m: thresholds_for(df[s["col"]], s) for m, s in SPECS.items()}
        for key, val in USER_QUALITY_THRESHOLDS.items():
            if val is not None and key in EDIT_KEYS:
                metric, bound = EDIT_KEYS[key]
                thr[metric][bound] = float(val)
        F = flag_matrix(df, thr)
    df["quality_score"] = quality_score(df)
    print_flag_table(df, F, thr, per_class)
    if task == "classification" and df["label"].notna().any():
        rate = F.any(axis=1).groupby(df["label"].fillna("(none)")).mean()
    # WHY: require a flag rate above both a data-relative floor (twice the overall flagged fraction) and 10%; this suppresses weak/noisy metric triggers.
        over = rate[(rate > max(2 * F.any(axis=1).mean(), 0.10))]
        if len(over):
            print(f"   WARNING: flagged share is much higher in {over.round(2).to_dict()}: those classes may look "
                  f"different by nature. Consider fences='per_class'.")
        conf = {}
        for col, lg in (("gray_mean", False), ("gray_std", False), ("lap_var", True), ("noise", True),
                        ("min_side", True), ("entropy", False)):
            e = eta2(_tf(df[col], lg), df["label"])
            if pd.notna(e) and e >= CONFOUND_ETA2:
                conf[col] = round(e, 2)
        if conf:
            print(f"   SHORTCUT RISK: these quality metrics separate the classes (eta^2): {conf}. A model could learn "
                  f"the quality instead of the content.")
            print(df.groupby("label")[["gray_mean", "gray_std", "lap_var", "min_side"]].median().round(1))
    else:
        conf = {}

    # ---- 4. show ----
    plot_distributions(df, thr, sdir / "metric_distributions.png", show)
    if counts is not None:
        plot_classes(counts, None, sdir / "classes_before.png", show)
    sheet_random(df, task, sdir / "random_samples.png", show)
    for m in SPECS:
        if F[m].any() and thr[m].get("lo") is not None or F[m].any() and thr[m].get("hi") is not None:
            sheet_metric(df, thr, m, sdir / f"flagged_{m}.png", show)

    # ---- 5. decide ----
    remove, action = pd.Series(False, index=df.index), "n"
    while True:
        action = ask_human("Quality filter. a = remove all flagged / c = confirm each metric / e = edit thresholds / "
                           "f = flag only, keep all / n = do nothing. Choose:", {"a", "c", "e", "f", "n"})
        if action == "e":
            if per_class:
                print("   limits are per class here: run with fences='global' to edit them")
                continue
            while True:
                s = ask_human("Thresholds as name=value separated by ';' (" + ", ".join(EDIT_KEYS) + "). "
                              "Enter = done:")
                if not s:
                    break
                for part in s.split(";"):
                    k, _, v = part.partition("=")
                    k = k.strip().lower()
                    if k not in EDIT_KEYS:
                        print(f"   unknown name: '{k}'")
                        continue
                    try:
                        thr[EDIT_KEYS[k][0]][EDIT_KEYS[k][1]] = float(v)
                    except ValueError:
                        print(f"   not a number: '{v}'")
            F = flag_matrix(df, thr)
            print_flag_table(df, F, thr)
            continue
        if action == "a":
            remove = F.any(axis=1)
        elif action == "c":
            for m, s in SPECS.items():
                k = int(F[m].sum())
                if k and ask_human(f"Remove the {k} image(s) flagged by {m} ({s['what']})? (y/n)", {"y", "n"}) == "y":
                    remove = remove | F[m]
        break

    if remove.any() and counts is not None:
        after = class_counts(df[~remove], task).reindex(counts.index).fillna(0)
        hit = {c: f"{int(counts[c])}->{int(after[c])}" for c in counts.index
               if counts[c] > 0 and (1 - after[c] / counts[c] > CLASS_LOSS_WARN or after[c] < MIN_CLASS <= counts[c])}
        if hit and ask_human(f"Uneven loss: these classes would shrink a lot: {hit}. Continue with the removal? "
                             f"(y/n)", {"y", "n"}) == "n":
            remove, action = pd.Series(False, index=df.index), "f"

    # ---- 6. save ----
    df["quality_flags"] = F.apply(lambda r: ",".join(m for m in SPECS if r[m]), axis=1)
    kept, gone = df[~remove].reset_index(drop=True), df[remove]
    mp, cp = OUT / f"{stem}_manifest_quality.csv", OUT / f"{stem}_image2_config.json"
    kept.to_csv(mp, index=False)
    if len(gone):
        gone[[c for c in ("path", "rel", "label", "quality_flags", "quality_score") + tuple(s["col"] for s in SPECS.values())
              if c in gone.columns]].to_csv(OUT / f"{stem}_quality_removed.csv", index=False)
    after_counts = class_counts(kept, task)
    if counts is not None:
        plot_classes(counts, after_counts, sdir / "classes_after.png", False)
    report = {"images_before": len(df), "images_after": len(kept), "action": action,
              "thresholds": thr, "flagged_per_metric": {m: int(F[m].sum()) for m in SPECS},
              "quantiles": {c: df[c].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(4).to_dict()
                            for c in rec},
              "class_counts_before": counts.to_dict() if counts is not None else None,
              "class_counts_after": after_counts.to_dict() if after_counts is not None else None,
              "class_correlated_quality": conf, "fences": "per_class" if per_class else "global"}
    rp = OUT / f"{stem}_quality_report.json"
    default = lambda o: o.item() if hasattr(o, "item") else str(o)
    rp.write_text(json.dumps(report, indent=2, default=default))
    cfg.update({"manifest": str(mp), "stage": "image2", "images": len(kept), "quality_report": str(rp),
                "quality_action": action, "removed_by_quality": int(remove.sum())})
    cp.write_text(json.dumps(cfg, indent=2, default=default))
    verb = {"a": "removed", "c": "removed", "f": "flagged (all kept)", "n": "none removed"}.get(action, "removed")
    return (f"{len(df)} images measured; flagged {int(F.any(axis=1).sum())}; {verb}: "
            f"{int(remove.sum()) if action in ('a', 'c') else 0}; kept {len(kept)}\n"
            f"Manifest: {mp}\nReport: {rp}\nSheets: {sdir}\nConfig: {cp}")



# =====================================================================
# MODULAR STEP FUNCTIONS (Used by LangGraph Image Pipeline)
# =====================================================================
def step_read_image_quality(config_path: str, workers: int = 8, fences: str = "global", show: bool = True) -> str:
    """Measure quality metrics, apply USER_QUALITY_THRESHOLDS, generate diagnostic sheets, and save state."""
    cfg = json.loads(Path(config_path).read_text())
    df = pd.read_csv(cfg["manifest"], keep_default_na=False, na_values=[""])
    task, n0 = cfg["task"], len(df)
    stem = Path(cfg["manifest"]).stem
    for suf in ("_manifest_clean", "_manifest"):
        stem = stem.replace(suf, "")
    sdir = OUT / stem / "sheets"
    sdir.mkdir(parents=True, exist_ok=True)

    src = df["clean_path"] if "clean_path" in df.columns else df["path"]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        q = pd.DataFrame(list(tqdm(ex.map(quality_one, src.tolist()), total=n0, desc="measuring quality")))
    df = pd.concat([df.drop(columns=[c for c in q.columns if c in df.columns]).reset_index(drop=True), q], axis=1)
    if "clean_path" not in df.columns:
        df["clean_path"] = df["path"]
    bad = ~df["q_ok"].astype(bool)
    df = df[~bad].drop(columns=["q_ok"] + (["q_error"] if "q_error" in df.columns else [])).reset_index(drop=True)
    if {"bytes", "width", "height"} <= set(df.columns):
        df["bpp"] = df["bytes"] * 8 / (df["width"] * df["height"])

    per_class = fences == "per_class" and task == "classification" and df["label"].notna().any()
    if per_class:
        F, thr = flags_by_class(df)
    else:
        thr = {m: thresholds_for(df[s["col"]], s) for m, s in SPECS.items()}
        for key, val in USER_QUALITY_THRESHOLDS.items():
            if val is not None and key in EDIT_KEYS:
                metric, bound = EDIT_KEYS[key]
                thr[metric][bound] = float(val)
        F = flag_matrix(df, thr)

    df["quality_score"] = quality_score(df)
    df["quality_flags"] = F.apply(lambda r: ",".join(m for m in SPECS if r[m]), axis=1)
    print_flag_table(df, F, thr, per_class)

    counts = class_counts(df, task)
    plot_distributions(df, thr, sdir / "metric_distributions.png", show)
    if counts is not None:
        plot_classes(counts, None, sdir / "classes_before.png", show)
    sheet_random(df, task, sdir / "random_samples.png", show)
    for m in SPECS:
        if F[m].any() and (thr[m].get("lo") is not None or thr[m].get("hi") is not None):
            sheet_metric(df, thr, m, sdir / f"flagged_{m}.png", show)

    mp = OUT / f"{stem}_manifest_qread.csv"
    tp = OUT / f"{stem}_quality_thresholds.json"
    cp = OUT / f"{stem}_qread_config.json"
    df.to_csv(mp, index=False)
    default = lambda o: o.item() if hasattr(o, "item") else str(o)
    tp.write_text(json.dumps(thr, indent=2, default=default))
    cfg.update({"manifest": str(mp), "stage": "qread", "quality_thresholds": str(tp), "per_class_fences": per_class})
    cp.write_text(json.dumps(cfg, indent=2, default=default))
    return f"Measured {len(df)} images; flagged {int(F.any(axis=1).sum())}\nManifest: {mp}\nConfig: {cp}"


def step_remove_bad_images(config_path: str, show: bool = True) -> str:
    """Remove bad images based on the user-defined / measured thresholds and save _image2_config.json."""
    cfg = json.loads(Path(config_path).read_text())
    df = pd.read_csv(cfg["manifest"], keep_default_na=False, na_values=[""])
    task = cfg["task"]
    stem = Path(cfg["manifest"]).stem.replace("_manifest_qread", "").replace("_manifest_clean", "").replace("_manifest", "")
    sdir = OUT / stem / "sheets"
    thr = json.loads(Path(cfg["quality_thresholds"]).read_text())
    per_class = bool(cfg.get("per_class_fences", False))

    F = flag_matrix(df, thr)
    counts = class_counts(df, task)
    remove, action = pd.Series(False, index=df.index), "n"

    while True:
        action = ask_human("Quality filter. a = remove all flagged / c = confirm each metric / e = edit thresholds / "
                           "f = flag only, keep all / n = do nothing. Choose:", {"a", "c", "e", "f", "n"})
        if action == "e":
            if per_class:
                print("   limits are per class here: run with fences='global' to edit them")
                continue
            while True:
                s = ask_human("Thresholds as name=value separated by ';' (" + ", ".join(EDIT_KEYS) + "). Enter = done:")
                if not s:
                    break
                for part in s.split(";"):
                    k, _, v = part.partition("=")
                    k = k.strip().lower()
                    if k in EDIT_KEYS:
                        try:
                            thr[EDIT_KEYS[k][0]][EDIT_KEYS[k][1]] = float(v)
                        except ValueError:
                            print(f"   not a number: '{v}'")
            F = flag_matrix(df, thr)
            print_flag_table(df, F, thr)
            continue
        if action == "a":
            remove = F.any(axis=1)
        elif action == "c":
            for m, s in SPECS.items():
                k = int(F[m].sum())
                if k and ask_human(f"Remove the {k} image(s) flagged by {m} ({s['what']})? (y/n)", {"y", "n"}) == "y":
                    remove = remove | F[m]
        break

    if remove.any() and counts is not None:
        after = class_counts(df[~remove], task).reindex(counts.index).fillna(0)
        hit = {c: f"{int(counts[c])}->{int(after[c])}" for c in counts.index
               if counts[c] > 0 and (1 - after[c] / counts[c] > CLASS_LOSS_WARN or after[c] < MIN_CLASS <= counts[c])}
        if hit and ask_human(f"Uneven loss: these classes would shrink a lot: {hit}. Continue? (y/n)", {"y", "n"}) == "n":
            remove, action = pd.Series(False, index=df.index), "f"

    df["quality_flags"] = F.apply(lambda r: ",".join(m for m in SPECS if r[m]), axis=1)
    kept, gone = df[~remove].reset_index(drop=True), df[remove]
    mp, cp = OUT / f"{stem}_manifest_quality.csv", OUT / f"{stem}_image2_config.json"
    kept.to_csv(mp, index=False)
    if len(gone):
        gone[[c for c in ("path", "rel", "label", "quality_flags", "quality_score") + tuple(s["col"] for s in SPECS.values())
              if c in gone.columns]].to_csv(OUT / f"{stem}_quality_removed.csv", index=False)

    after_counts = class_counts(kept, task)
    if counts is not None:
        plot_classes(counts, after_counts, sdir / "classes_after.png", False)
    rp = OUT / f"{stem}_quality_report.json"
    default = lambda o: o.item() if hasattr(o, "item") else str(o)
    rp.write_text(json.dumps({
        "images_before": len(df), "images_after": len(kept), "action": action,
        "thresholds": thr, "flagged_per_metric": {m: int(F[m].sum()) for m in SPECS},
        "class_counts_before": counts.to_dict() if counts is not None else None,
        "class_counts_after": after_counts.to_dict() if after_counts is not None else None,
    }, indent=2, default=default))

    cfg.update({"manifest": str(mp), "stage": "image2", "images": len(kept), "quality_report": str(rp),
                "quality_action": action, "removed_by_quality": int(remove.sum())})
    cp.write_text(json.dumps(cfg, indent=2, default=default))
    return f"Kept {len(kept)} of {len(df)} images (removed: {int(remove.sum())})\nManifest: {mp}\nConfig: {cp}"

# =====================================================================
# IMAGE-0: INTAKE. Ask the task, where the labels are, which images belong together
# (video / patient / scene), the model and the split wishes. Builds a manifest. Opens NO image.
# =====================================================================
import os
import re
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from langchain_core.tools import tool
from src_image.image_config import OUT_IMG_DIR as OUT, ask_human

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
SPECIAL_EXTS = {".dcm", ".nii"}                      # need special readers: listed, not in the manifest
SPLIT_NAMES = {"train", "training", "val", "valid", "validation", "test", "testing"}
SPLIT_NORM = {"training": "train", "valid": "val", "validation": "val", "testing": "test"}
TASK_NAMES = {"c": "classification", "m": "multilabel", "d": "detection", "s": "segmentation",
              "r": "regression", "u": "unlabeled"}
FAMILIES = {"p": "pretrained", "y": "detector", "s": "scratch", "o": "other"}
MIN_CLASS = 10
LOW_COVERAGE = 0.80


# ---------- asking ----------

# Collect a path and verify that it points to the requested file/folder type.
def _ask_path(prompt, kind="file", allow_blank=False):
    """
    Collect and validate a filesystem path from the operator.

        Purpose:
            Keep path entry and path-kind checks consistent across setup prompts.

        Args:
            prompt: Prompt displayed to the operator.
            kind: Expected path kind (as interpreted by this notebook).
            allow_blank: Whether an empty response is accepted.

        Returns:
            A validated path value, or the blank value when permitted.

        Side effects and assumptions:
            Uses interactive input and filesystem checks. Verify behaviour for
            missing paths, directories supplied where files are expected, and
            inaccessible locations.
    """
    # LOGIC / DESIGN INTUITION:
    # Path validation is performed before downstream file operations so later functions can assume the
    # path exists and has the expected file/folder type. Resolve and normalize paths at the boundary
    # rather than scattering path checks throughout the pipeline.
    while True:
        a = ask_human(prompt)
        if a == "" and allow_blank:
            return ""
        p = Path(a.strip('"'))
        if (kind == "file" and p.is_file()) or (kind == "dir" and p.is_dir()):
            return str(p)
        print(f"   not found: {a}")


# Collect a column name that exists in the supplied list.
def _ask_column(prompt, cols, allow_blank=False):
    """
    Ask the operator to choose a column from an available schema.

        Purpose:
            Prevent later annotation-import logic from relying on a guessed column.

        Args:
            prompt: Question shown to the operator.
            cols: Available column names.
            allow_blank: Whether skipping the selection is permitted.

        Returns:
            The selected column name, or the empty/skip value when allowed.

        Test:
            Cover exact names, invalid names, blank input, and duplicate-looking names.
    """
    # LOGIC / DESIGN INTUITION:
    # The available-column check prevents a typo or ambiguous user choice from becoming a KeyError
    # later. Keep the returned name exactly aligned with the DataFrame schema.
    cols = list(cols)
    while True:
        a = ask_human(prompt)
        if (a == "" and allow_blank) or a in cols:
            return a
        print(f"   '{a}' is not a column. Columns: {cols[:20]}")


# Read a number, clamp it to the allowed range, and use the default if conversion fails.
def _ask_int(prompt, default, lo, hi):
    """
    Read an integer setting within an allowed range.

        Purpose:
            Validate numeric configuration at the point where it is entered.

        Args:
            prompt: Prompt shown to the operator.
            default: Value used when the operator accepts the default.
            lo: Inclusive lower bound.
            hi: Inclusive upper bound.

        Returns:
            An integer satisfying the configured bounds.

        Test:
            Check default, lower/upper boundaries, non-numeric input, and out-of-range values.
    """
    # LOGIC / DESIGN INTUITION:
    # The conversion is inside validation so malformed text never reaches code that expects an
    # integer. Range checks enforce the business constraint, not merely Python's ability to parse the
    # value.
    try:
    # WHY: nested clamps enforce lo <= value <= hi: max applies the lower bound first, then min applies the upper bound.
        return int(min(max(float(ask_human(prompt)), lo), hi))
    except ValueError:
        return default


# ---------- scanning and matching ----------
# Walk through the image folder recursively and collect supported image paths.

def scan_images(root):
    root = Path(root)
    rows, special = [], []

    for dp, dn, fn in os.walk(root):
        # Ignore hidden folders and segmentation masks
        dn[:] = [
            d for d in dn
            if not d.startswith(".") and d.lower() != "masks"
        ]

        for f in fn:
            p = Path(dp) / f
            ext = p.suffix.lower()

            if f.lower().endswith(".nii.gz") or ext in SPECIAL_EXTS:
                special.append(str(p))

            elif ext in IMG_EXTS:
                rows.append({
                    "path": str(p),
                    "rel": p.relative_to(root).as_posix(),
                    "name": f,
                    "stem": p.stem,
                    "ext": ext,
                    "bytes": p.stat().st_size
                })

    imgs = pd.DataFrame(rows)

    if len(imgs):
        imgs = imgs.sort_values("rel").reset_index(drop=True)

    return imgs, special



# Build a lookup function that connects annotation/table file names to image rows.
def _matcher(imgs):
    """
    Build a lookup function that maps annotation filenames to image records.

        Purpose:
            Match external annotation references to scanned images while avoiding
            ambiguous filename matches.

        Args:
            imgs: Image inventory containing relative paths and names.

        Returns:
            A callable that resolves a supplied key to a matching image position
            or the implementation's not-found/ambiguous result.

        Assumptions and risks:
            Matching precedence is relative path, then unique filename, then unique
            stem. A non-unique stem must not be silently assigned to an arbitrary image.

        Test:
            Include exact relative paths, unique names, duplicate basenames, and unknown keys.
    """
    # LOGIC / DESIGN INTUITION:
    # Matching is staged from stronger evidence to weaker evidence so a confident exact match is not
    # displaced by a fuzzy candidate. Similarity scores are heuristics; ambiguous matches should be
    # reviewed rather than silently accepted.
    by_rel = {r.lower(): i for i, r in enumerate(imgs["rel"])}

# Helper function: uniq.
    def uniq(col):
        """
        Return the distinct values used by the associated column helper.

            Purpose:
                Present available values without requiring callers to duplicate
                null handling and uniqueness logic.

            Args:
                col: A pandas Series or column-like input.

            Returns:
                The unique values in the order/format produced by this helper.

            Test:
                Include missing values, repeated values, mixed types, and an empty Series.
        """
        s = imgs[col].str.lower()
        vc = s.value_counts()
        return {v: i for i, v in enumerate(s) if vc[v] == 1}
    by_name, by_stem = uniq("name"), uniq("stem")

# Helper function: find.
    def find(key):
        """
        Resolve a lookup key using the image matcher.

            Purpose:
                Provide one consistent entry point for mapping annotation references
                to image records.

            Args:
                key: Relative path, filename, or stem supplied by an annotation source.

            Returns:
                The matching image position/result, or the helper's not-found result.

            Assumptions:
                Ambiguous matches must be treated as unresolved rather than guessed.
        """
        k = str(key).replace("\\", "/").strip().lower()
        for d, kk in ((by_rel, k), (by_name, Path(k).name), (by_stem, Path(k).stem)):
            if kk in d:
                return d[kk]
        return None
    return find


# Load a supported tabular file into a pandas DataFrame.
def _read_table(path):
    """
    Load a tabular annotation or metadata file.

        Purpose:
            Normalize external tabular input into a DataFrame for schema inspection
            and row-to-image matching.

        Args:
            path: Path to the supported table file.

        Returns:
            A pandas DataFrame.

        Failure modes:
            Unsupported formats, malformed files, missing columns, and encoding
            problems should be surfaced to the caller with useful context.

        Test:
            Exercise each supported format and malformed/empty files.
    """
    # LOGIC / DESIGN INTUITION:
    # Centralizing table loading gives the rest of the pipeline one predictable input boundary.
    # Explicit parsing and missing-value policy matter because automatic CSV inference can turn
    # meaningful text tokens into NaN.
    p = str(path).lower()
    if p.endswith((".xlsx", ".xls")):
        return pd.read_excel(path, dtype=str).fillna("")
    if p.endswith((".json", ".jsonl")):
        return pd.read_json(path, lines=p.endswith(".jsonl"))
    return pd.read_csv(path, sep=None, engine="python", dtype=str, keep_default_na=False)


# Ask for a table path, load it, and show its available columns.
def _ask_table(allow_blank=False):
    """
    Ask the operator for an annotation table and inspect its availability.

        Purpose:
            Make optional external tabular annotations an explicit setup choice.

        Args:
            allow_blank: Whether the operator may proceed without a table.

        Returns:
            The selected table information, or the skip value when permitted.

        Side effects:
            Uses interactive input and filesystem validation.
    """
    # LOGIC / DESIGN INTUITION:
    # The human selects a table only after candidate files are identified. This keeps file discovery
    # separate from the semantic decision about which table contains labels.
    path = _ask_path("Path to the table (CSV, Excel or JSON):", "file", allow_blank)
    if not path:
        return None, None
    table = _read_table(path)
    print(f"   table: {len(table)} rows; columns: {list(table.columns)[:15]}")
    return table, _ask_column("Column with the image file name or path (name):", table.columns)


# Convert file references in a table into row positions in the image manifest.
def match_rows(imgs, table, file_col):
    """
    Match rows from an annotation table to the scanned image inventory.

        Purpose:
            Join external labels/annotations to the correct image records without
            relying on row order.

        Args:
            imgs: Scanned image records.
            table: External annotation DataFrame.
            file_col: Table column containing image filenames or paths.

        Returns:
            The matched records/result structure produced by this implementation.

        Assumptions and risks:
            Unmatched and ambiguous rows must be reported; duplicate table references
            should not silently overwrite earlier annotations.

        Test:
            Include matched, unmatched, ambiguous, duplicate, and missing file references.
    """
    # LOGIC / DESIGN INTUITION:
    # Rows are matched using stable keys rather than relying on row order. Row order can change after
    # sorting, filtering, or exporting, whereas a validated key provides a reproducible join
    # relationship.
    find = _matcher(imgs)
    return np.array([-1 if (i := find(f)) is None else i for f in table[file_col]])


# ---------- labels: classification, multi-label, regression ----------
# Ask how multiple labels are represented and return the parsed class information.
def _multilabel_values(table):
    """
    Normalize a table column into multi-label values.

        Purpose:
            Convert the external table's label representation into the pipeline's
            expected multi-label structure.

        Args:
            table: Annotation DataFrame containing the relevant label data.

        Returns:
            Normalized multi-label values in the implementation's expected form.

        Test:
            Cover separators, whitespace, empty labels, repeated labels, and missing values.
    """
    # LOGIC / DESIGN INTUITION:
    # Multi-label text is converted into a normalized collection of labels. Splitting and trimming
    # prevents whitespace variants such as 'cat' and ' cat' from becoming different classes;
    # deduplication avoids counting the same label twice in one record.
    form = ask_human("Multi-label format? o = one column per class (0/1) / d = one column holding several labels "
                     "separated by a delimiter. Choose:", {"o", "d"})
    if form == "o":
        while True:
            cols = [c.strip() for c in ask_human("Class columns (comma-separated names):").split(",") if c.strip()]
            if cols and all(c in table.columns for c in cols):
                break
            print(f"   every name must be a column: {list(table.columns)[:15]}")
        pos = table[cols].apply(lambda s: s.astype(str).str.strip().str.lower().isin({"1", "1.0", "true", "yes"}))
        return pos.apply(lambda r: "|".join(c for c in cols if r[c]), axis=1)
    col = _ask_column("Column with the labels (name):", table.columns)
    sep = ask_human("Delimiter between labels (| , ; or the word space). Enter = |:") or "|"
    sep = " " if sep.lower() == "space" else sep
    return table[col].astype(str).map(lambda s: "|".join(sorted(x.strip() for x in s.split(sep) if x.strip())))


# Collect image labels from the selected source and attach them to the image records.
def collect_labels(imgs, task):
    """
    Collect image-level labels for the selected learning task.

        Purpose:
            Support classification, multi-label, regression, or unlabeled setup
            without mixing task-specific assumptions.

        Args:
            imgs: Scanned image records.
            task: Selected task type.

        Returns:
            Label information and/or updated image records as defined by the implementation.

        Side effects:
            May ask the operator to select or import labels. Verify that every label
            is associated with the intended image.

        Test:
            Exercise each supported task and incomplete/ambiguous label input.
    """
    # LOGIC / DESIGN INTUITION:
    # Label collection consolidates annotations from supported sources into one canonical
    # representation. Conflicts and missing labels need explicit handling because silently choosing
    # one source can introduce label noise.
    ctx, info = {"table": None, "file_col": None}, {"source": "none"}
    imgs["label"] = None
    if task == "u":
        return ctx, info
    src = "t"
    if task == "c":
        src = ask_human("Where are the labels? f = folder names (one folder per class) / t = a table (CSV, Excel, "
                        "JSON) / n = part of the file name (regex) / x = not available yet. Choose:",
                        {"f", "t", "n", "x"})
    if src == "x":
        return ctx, info
    if src == "f":
        imgs["label"] = imgs["rel"].map(lambda r: r.split("/")[-2] if r.count("/") >= 1 else None)
        if set(imgs["label"].dropna().unique()) <= SPLIT_NAMES:
            print("   WARNING: the folder names look like split names (train/test), not classes.")
        info["source"] = "folder"
    elif src == "n":
        while True:
            rx = ask_human("Regex for the label with ONE capture group, applied to the file name without extension "
                           "(e.g. ^(cat|dog)_):")
            try:
                pat = re.compile(rx)
                if pat.groups < 1:
                    raise re.error("needs a capture group")
                break
            except re.error as e:
                print(f"   bad regex: {e}")
        imgs["label"] = imgs["stem"].map(lambda s: m.group(1) if (m := pat.search(s)) else None)
        info.update(source="filename-regex", regex=rx)
    else:
        table, file_col = _ask_table()
        ctx.update(table=table, file_col=file_col)
        idx = match_rows(imgs, table, file_col)
        if task == "c":
            col = _ask_column("Label column (name):", table.columns)
            vals = table[col].astype(str).str.strip()
        elif task == "r":
            col = _ask_column("Target column (a number per image):", table.columns)
            vals = pd.to_numeric(table[col], errors="coerce")
            info["non_numeric_targets"] = int(vals.isna().sum())
        else:
            col, vals = "(several)", _multilabel_values(table)
        m = pd.DataFrame({"pos": idx, "val": vals.values})
        m = m[(m["pos"] >= 0) & m["val"].notna() & (m["val"].astype(str) != "")]
        info.update(source="table", label_column=col, table_rows=len(table),
                    table_rows_without_image=int((idx < 0).sum()),
                    label_conflicts=int((m.groupby("pos")["val"].nunique() > 1).sum()))
        first = m.drop_duplicates("pos").set_index("pos")["val"]
        if task == "r":
            imgs["target"] = np.nan
            imgs.loc[first.index, "target"] = first.values.astype(float)
        else:
            imgs.loc[first.index, "label"] = first.values
    return ctx, info


# ---------- labels: detection and segmentation (presence and counts only; deep checks come later) ----------
# Read class names from a supported names file.
def _read_names(path):
    """
    Read class names from a label-name file.

        Purpose:
            Convert dataset-specific class-name metadata into a canonical ordered list.

        Args:
            path: Class-name file path.

        Returns:
            Ordered class names used by annotation parsers and exporters.

        Assumptions:
            Class order can be semantically significant for formats such as YOLO;
            do not sort or deduplicate unless the format contract permits it.

        Test:
            Include blank lines, duplicate names, Unicode names, and missing files.
    """
    # LOGIC / DESIGN INTUITION:
    # Class names are read once and normalized into a consistent vocabulary. Stable class ordering
    # matters because numeric class IDs in annotation formats refer to positions in this vocabulary.
    p = Path(path)
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml
        names = yaml.safe_load(p.read_text(encoding="utf-8")).get("names", [])
        return list(names.values()) if isinstance(names, dict) else list(names)
    return [x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


# Read COCO-format annotations and map image annotations to the manifest.
def ann_coco(imgs, path):
    """
    Parse annotations in COCO JSON format and associate them with images.

        Purpose:
            Import object categories, image references, and geometric annotations
            from a COCO-style dataset.

        Args:
            imgs: Scanned image inventory.
            path: COCO annotation JSON path.

        Returns:
            Parsed annotations in the notebook's common internal representation.

        Assumptions and risks:
            COCO image IDs, category IDs, and annotation image IDs must be joined
            by identifiers, not by incidental row order. Validate malformed boxes
            and unknown image/category references.

        Test:
            Include missing image IDs, empty annotations, multiple objects, and
            segmentation polygons.
    """
    # LOGIC / DESIGN INTUITION:
    # COCO annotations are linked through image IDs rather than assuming annotation order matches
    # image order. Bounding boxes and category IDs must be converted carefully because COCO uses [x,
    # y, width, height], not corner coordinates.
    data, find, n = json.loads(Path(path).read_text(encoding="utf-8")), _matcher(imgs), len(imgs)
    has, cnt, labs, id2pos = np.zeros(n, bool), np.zeros(n, int), [set() for _ in range(n)], {}
    for im in data.get("images", []):
        i = find(im.get("file_name", ""))
        if i is not None:
            id2pos[im["id"]], has[i] = i, True
    cats = {c["id"]: c["name"] for c in data.get("categories", [])}
    for a in data.get("annotations", []):
        i = id2pos.get(a.get("image_id"))
        if i is not None:
            cnt[i] += 1
            labs[i].add(cats.get(a.get("category_id"), str(a.get("category_id"))))
    return {"has": has, "n": cnt, "labels": labs, "ref": [path if h else "" for h in has],
            "classes": sorted(cats.values()), "orphans": len(data.get("images", [])) - int(has.sum()), "bad": 0}


# Read YOLO text annotations and map them to the manifest.
def ann_yolo(imgs, folder, names_file, seg=False):
    """
    Parse YOLO-format label files for detection or segmentation.

        Purpose:
            Convert per-image YOLO text annotations into the internal annotation schema.

        Args:
            imgs: Scanned image inventory.
            folder: Directory containing per-image label files.
            names_file: Optional class-name metadata file.
            seg: Whether the files contain segmentation polygons rather than boxes.

        Returns:
            Parsed annotations associated with the corresponding images.

        Assumptions and risks:
            YOLO coordinates are commonly normalized; confirm the exact format variant,
            class-index ordering, and polygon/box field counts before conversion.

        Test:
            Cover missing label files, invalid class IDs, malformed rows, boxes at
            image edges, and segmentation rows.
    """
    # LOGIC / DESIGN INTUITION:
    # YOLO coordinates are normalized relative to image width and height. The conversion uses x_center
    # = (x_min+x_max)/2, y_center = (y_min+y_max)/2, box_width = x_max-x_min, and box_height = y_max-
    # y_min; dividing by image dimensions maps pixels into the 0–1 range.
    root, files, n = Path(folder), {}, len(imgs)
    for p in root.rglob("*.txt"):
        files.setdefault(p.stem.lower(), p)
    classes = _read_names(names_file) if names_file else []
    has, cnt, labs, ref, bad = np.zeros(n, bool), np.zeros(n, int), [set() for _ in range(n)], [""] * n, 0
    for i, rel in enumerate(imgs["rel"]):
        p = root / Path(rel).with_suffix(".txt")
        p = p if p.exists() else files.get(imgs.at[i, "stem"].lower())
        if p is None:
            continue
        has[i], ref[i] = True, str(p)
        for line in p.read_text(encoding="utf-8").splitlines():
            t = line.split()
            if not t:
                continue
            ok = len(t) == 5 if not seg else (len(t) >= 7 and len(t) % 2 == 1)
            try:
                [float(x) for x in t]
            except ValueError:
                ok = False
            bad += 0 if ok else 1
            cnt[i] += 1
            c = int(float(t[0])) if t[0].replace(".", "", 1).isdigit() else -1
            labs[i].add(classes[c] if 0 <= c < len(classes) else str(c))
    return {"has": has, "n": cnt, "labels": labs, "ref": ref, "classes": classes, "orphans": 0, "bad": bad}


# Read Pascal VOC XML annotations and map them to the manifest.
def ann_voc(imgs, folder):
    """
    Parse Pascal VOC XML annotations.

        Purpose:
            Import object classes and bounding boxes from VOC-style XML files.

        Args:
            imgs: Scanned image inventory.
            folder: Directory containing XML annotation files.

        Returns:
            Parsed annotations in the common internal representation.

        Assumptions and risks:
            XML filenames must map unambiguously to images. Confirm whether coordinates
            are one-based/inclusive and convert consistently to the pipeline convention.

        Test:
            Include multiple objects, missing XML files, malformed XML, and out-of-bounds boxes.
    """
    # LOGIC / DESIGN INTUITION:
    # VOC XML stores corner coordinates, so parsing must preserve the xmin/ymin/xmax/ymax meaning and
    # account for coordinate conventions (some formats are one-based). Validate the parsed box against
    # the actual image dimensions.
    files, n = {p.stem.lower(): p for p in Path(folder).rglob("*.xml")}, len(imgs)
    has, cnt, labs, ref, bad = np.zeros(n, bool), np.zeros(n, int), [set() for _ in range(n)], [""] * n, 0
    for i, stem in enumerate(imgs["stem"]):
        p = files.get(stem.lower())
        if p is None:
            continue
        has[i], ref[i] = True, str(p)
        try:
            objs = ET.parse(p).getroot().findall("object")
            cnt[i] = len(objs)
            labs[i] = {o.findtext("name", "?") for o in objs}
        except ET.ParseError:
            bad += 1
    classes = sorted({c for s in labs for c in s})
    return {"has": has, "n": cnt, "labels": labs, "ref": ref, "classes": classes, "orphans": 0, "bad": bad}


# Match segmentation mask image files to the original images.
def ann_masks(imgs, folder, suffix):
    """
    Import segmentation annotations stored as mask images.

        Purpose:
            Associate pixel-level class masks with their source images.

        Args:
            imgs: Scanned image inventory.
            folder: Directory containing mask files.
            suffix: Filename suffix used to locate a mask for an image.

        Returns:
            Parsed mask references or annotation records.

        Assumptions and risks:
            Mask dimensions must correspond to the source image, and pixel values
            must map to a documented class-ID convention.

        Test:
            Include missing masks, mismatched dimensions, unknown pixel IDs, and empty masks.
    """
    # LOGIC / DESIGN INTUITION:
    # A mask encodes class membership per pixel. Unique pixel values are interpreted as class IDs, so
    # the mapping between mask values and class names must be explicit and stable.
    idx = {p.stem.lower(): str(p) for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXTS}
    ref = [idx.get((s + suffix).lower(), "") for s in imgs["stem"]]
    has = np.array([bool(r) for r in ref])
    return {"has": has, "n": None, "labels": None, "ref": ref, "classes": [], "orphans": 0, "bad": 0}


# Read bounding-box annotations stored in a table.
def ann_table_boxes(imgs, table, file_col):
    """
    Convert tabular box annotations into the internal annotation schema.

        Purpose:
            Support annotation tables where image path, class, and box coordinates
            are stored in separate columns.

        Args:
            imgs: Scanned image inventory.
            table: Annotation DataFrame.
            file_col: Column identifying the image.

        Returns:
            Per-image box annotations in the common internal representation.

        Assumptions and risks:
            Coordinate convention and units must be known (pixel or normalized).
            Invalid numeric values and unmatched images must be reported.

        Test:
            Cover multiple boxes per image, invalid coordinates, and missing columns.
    """
    # LOGIC / DESIGN INTUITION:
    # Tabular boxes must be joined to the correct image and class columns. Coordinate conversion
    # should happen only after the coordinate convention and image dimensions are known.
    cls_col = _ask_column("Column with the class of each box (name), or Enter if none:", table.columns, True)
    idx, n = match_rows(imgs, table, file_col), len(imgs)
    has, cnt, labs = np.zeros(n, bool), np.zeros(n, int), [set() for _ in range(n)]
    for r, i in enumerate(idx):
        if i >= 0:
            has[i], cnt[i] = True, cnt[i] + 1
            if cls_col:
                labs[i].add(str(table[cls_col].iloc[r]))
    classes = sorted({c for s in labs for c in s})
    return {"has": has, "n": cnt, "labels": labs, "ref": [""] * n, "classes": classes,
            "orphans": int((idx < 0).sum()), "bad": 0}


# Choose the annotation format and call the matching parser.
def collect_annotations(imgs, task):
    """
    Collect object-detection or segmentation annotations from supported sources.

        Purpose:
            Provide one task-aware entry point for importing annotations from
            COCO, YOLO, VOC, masks, or tabular data.

        Args:
            imgs: Scanned image inventory.
            task: Requested annotation task.

        Returns:
            Annotation records and associated class metadata.

        Side effects:
            May prompt for source selection and read annotation files. Preserve
            source provenance so imported labels can be traced.

        Test:
            Verify each supported source and reject incompatible task/source combinations.
    """
    # LOGIC / DESIGN INTUITION:
    # This function acts as an adapter across annotation formats. The goal is to convert each source
    # into one internal schema so downstream code does not need format-specific branches.
    info = {"source": "annotation"}
    if task == "d":
        fmt = ask_human("Annotation format? c = COCO json / y = YOLO txt files / v = Pascal VOC xml / "
                        "t = a table with one row per box. Choose:", {"c", "y", "v", "t"})
    else:
        fmt = ask_human("Mask format? m = a folder of mask images / c = COCO json (polygons or RLE) / "
                        "y = YOLO segmentation txt files. Choose:", {"m", "c", "y"})
    if fmt == "c":
        res = ann_coco(imgs, _ask_path("Path to the COCO json file:", "file"))
    elif fmt in ("y", "v", "m"):
        folder = _ask_path("Folder with the annotation files:", "dir")
        if fmt == "y":
            nf = _ask_path("Class names file (.txt or .yaml), or Enter to skip:", "file", True)
            res = ann_yolo(imgs, folder, nf, seg=(task == "s"))
        elif fmt == "v":
            res = ann_voc(imgs, folder)
        else:
            res = ann_masks(imgs, folder, ask_human("Mask file name suffix (e.g. _mask), or Enter for none:"))
    else:
        table, file_col = _ask_table()
        res = ann_table_boxes(imgs, table, file_col)
    info.update(format={"c": "coco", "y": "yolo", "v": "voc", "t": "table", "m": "mask-folder"}[fmt],
                annotation_entries_without_image=res["orphans"], malformed_entries=res["bad"])
    imgs["has_annotation"] = res["has"]
    imgs["ann_ref"] = res["ref"]
    imgs["n_objects"] = res["n"] if res["n"] is not None else np.nan
    imgs["label"] = ["|".join(sorted(s)) if s else None for s in res["labels"]] if res["labels"] is not None else None
    info["classes_declared"] = res["classes"]
    return info


# ---------- groups: frames of one video, one patient, one scene, one source ----------
# Look for repeated filename prefixes that may identify related frames/images.
def suggest_group(imgs):
    """
    Ask whether images should be grouped into indivisible split units.

        Purpose:
            Identify relationships such as patient, video, scene, or source group
            that must remain together to prevent train/test leakage.

        Args:
            imgs: Image records and available metadata.

        Returns:
            Grouping context/selection used by the group-building stage.

        Test:
            Check datasets with and without usable group metadata.
    """
    # LOGIC / DESIGN INTUITION:
    # Grouping recommendations are intended to prevent correlated samples from crossing train/test
    # boundaries. The group key should represent the real independent unit (patient, subject, video,
    # scene, etc.), not merely a convenient column.
    pref = imgs["stem"].str.replace(r"[_\-\s.]*\d+$", "", regex=True)
    vc = pref.value_counts()
    if 2 <= len(vc) < 0.5 * len(imgs) and vc.median() >= 5:
        return pref, vc
    return None, None


# Ask how related images should be grouped to avoid split leakage.
def build_group(imgs, ctx):
    """
    Construct group identifiers for images that must stay in one split.

        Purpose:
            Convert the selected grouping context into a stable per-image group key.

        Args:
            imgs: Image records.
            ctx: Grouping configuration or selected metadata context.

        Returns:
            Group identifiers aligned with the image records.

        Assumptions:
            Missing group values need a deliberate policy; independent images should
            not accidentally collapse into one shared missing-value group.

        Test:
            Include repeated groups, missing group keys, and unique-image fallback.
    """
    # LOGIC / DESIGN INTUITION:
    # Group construction maps related images to a shared split unit. Union-find style merging, when
    # used, creates connected components: if A is linked to B and B to C, all three must remain
    # together to prevent indirect leakage.
    sug, vc = suggest_group(imgs)
    opts = {"n", "t", "f", "p"} | ({"a"} if sug is not None else set())
    if sug is not None:
        print(f"\nThe file names look like frames of {len(vc)} sources, e.g. {vc.index[:4].tolist()} "
              f"({int(vc.median())} images each).")
    q = ("Do some images belong together and must stay in the same split (frames of one video, images of one patient, "
         "one scene or one source)? n = no / t = a column in a table / f = a parent folder / p = part of the file "
         "path (regex)" + (" / a = use the suggestion above" if sug is not None else "") + ". Choose:")
    group, info = None, {"mode": "none"}
    while True:
        mode = ask_human(q, opts)
        info = {"mode": mode}
        if mode == "n":
            group = None
            break
        if mode == "a":
            group, info["mode"] = sug, "filename-prefix"
        elif mode == "f":
            lvl = _ask_int("Folder level: 1 = the folder directly above the image, 2 = the one above that. "
                           "Enter = 1:", 1, 1, 10)
            group = imgs["rel"].map(lambda r: r.split("/")[-1 - lvl] if r.count("/") >= lvl else None)
            info["level"] = lvl
        elif mode == "p":
            rx = ask_human("Regex with ONE capture group, applied to the relative path (e.g. (video\\d+)):")
            try:
                pat = re.compile(rx)
                if pat.groups < 1:
                    raise re.error("needs a capture group")
            except re.error as e:
                print(f"   bad regex: {e}")
                continue
            group = imgs["rel"].map(lambda r: m.group(1) if (m := pat.search(r)) else None)
            info["regex"] = rx
        else:
            table, file_col = ctx["table"], ctx["file_col"]
            if table is None:
                table, file_col = _ask_table()
            gcol = _ask_column("Group column in the table (name):", table.columns)
            idx = match_rows(imgs, table, file_col)
            g = pd.Series(table[gcol].values)[idx >= 0]
            group = pd.Series(None, index=imgs.index, dtype=object)
            group.loc[idx[idx >= 0]] = g.values
            info["column"] = gcol
        share = float(group.notna().mean())
        if share < 0.9 and ask_human(f"Only {share:.0%} of the images got a group. Use it anyway? (y/n)",
                                     {"y", "n"}) == "n":
            continue
        break
    order, ordered = None, False
    if group is not None:
        g = group.fillna("__nogroup__")
        sizes = g.value_counts()
        info.update(n_groups=int(len(sizes)), images_per_group={"min": int(sizes.min()),
                    "median": float(sizes.median()), "max": int(sizes.max())}, images_without_group=int(group.isna().sum()))
        if len(sizes) < 10:
            print(f"   WARNING: only {len(sizes)} groups: a clean train/val/test split may be impossible.")
        if sizes.iloc[0] > 0.4 * len(g):
            print(f"   WARNING: one group holds {sizes.iloc[0] / len(g):.0%} of all images.")
        lab = imgs["label"].fillna("__none__")
        if lab.nunique() > 1 and len(sizes) == lab.nunique() and (pd.crosstab(g, lab) > 0).sum(axis=1).max() == 1:
            print("   WARNING: the group is the same as the label. Pick another group or answer n.")
        if ask_human("Does the order inside a group matter (consecutive frames, a time series)? (y/n)",
                     {"y", "n"}) == "y":
            ordered = True
            col = ""
            if ctx["table"] is not None:
                col = ask_human("Order column in your table (name), or Enter to use the number at the end of the "
                                "file name:")
            if col and col in ctx["table"].columns:
                idx = match_rows(imgs, ctx["table"], ctx["file_col"])
                order = pd.Series(np.nan, index=imgs.index)
                v = pd.to_numeric(ctx["table"][col], errors="coerce").values
                order.loc[idx[idx >= 0]] = v[idx >= 0]
                info["order_source"] = f"table column '{col}'"
            else:
                order = pd.to_numeric(imgs["stem"].str.extract(r"(\d+)(?!.*\d)")[0], errors="coerce")
                info["order_source"] = "number at the end of the file name"
    return group, order, ordered, info


# Check whether folder names already indicate train/validation/test splits.
def existing_split(imgs):
    """
    Detect an existing train/validation/test assignment in image metadata or paths.

        Purpose:
            Avoid re-splitting a dataset whose directory structure or metadata already
            defines a partition.

        Args:
            imgs: Image records with path and optional split metadata.

        Returns:
            Existing split assignments when a usable split is detected, otherwise
            the implementation's no-existing-split result.

        Risks:
            Validate aliases and ensure at least two meaningful split values exist;
            do not infer a split from unrelated folder names.
    """
    # LOGIC / DESIGN INTUITION:
    # Existing split metadata is preferred over creating a new random partition because re-splitting
    # can invalidate prior evaluation results. The result must be normalized to the canonical split
    # vocabulary.
    top = imgs["rel"].map(lambda r: r.split("/")[0].lower() if "/" in r else "")
    if len(set(top.unique()) & SPLIT_NAMES) >= 2:
        return top.map(lambda t: SPLIT_NORM.get(t, t) if t in SPLIT_NAMES else None)
    return None


# =====================================================================
# THE TOOL
# =====================================================================
@tool
# Run the intake workflow and save the image manifest and configuration.
def image_setup(root: str = "") -> str:
    """
    Configure the image dataset and create the initial pipeline manifest.

        Purpose:
            Orchestrate task selection, image discovery, label/annotation import,
            grouping metadata, and detection of any pre-existing split.

        Args:
            root: Dataset root directory; an empty value may trigger an interactive prompt.

        Returns:
            A status message and/or path to the setup configuration and manifest.

        Side effects:
            Reads source files and writes setup artifacts/configuration. The source
            dataset should remain unchanged.

        Engineering checks:
            Validate paths, task/source compatibility, image-to-label matching,
            reproducibility, and the completeness of the saved manifest.
    """
    # LOGIC / DESIGN INTUITION:
    # This is an orchestration function: it coordinates intake decisions and persists a
    # manifest/configuration. Keep it thin enough that individual parsing and validation behaviours
    # remain testable in their helper functions.
    root = root or _ask_path("Folder with the images (searched recursively):", "dir")
    imgs, special = scan_images(root)
    if imgs.empty:
        return f"No images with extensions {sorted(IMG_EXTS)} found under {root}."
    n, warns = len(imgs), []
    print(f"\nFound {n} images {imgs['ext'].value_counts().to_dict()}" +
          (f" and {len(special)} DICOM/NIfTI file(s) (special readers needed, not included)" if special else ""))

    task = ask_human("Task? c = classification (one label per image) / m = multi-label / d = object detection / "
                     "s = segmentation / r = regression (a number per image) / u = no labels. Choose:", set(TASK_NAMES))
    if task in ("d", "s"):
        ctx, info = {"table": None, "file_col": None}, collect_annotations(imgs, task)
        imgs["has_label"] = imgs["has_annotation"]
    else:
        ctx, info = collect_labels(imgs, task)
        imgs["has_label"] = imgs["target"].notna() if task == "r" else imgs["label"].notna()

    # ---- coverage ----
    labelled = int(imgs["has_label"].sum())
    if task != "u" and info["source"] != "none":
        cov = labelled / n
        print(f"\nLabels matched {labelled} of {n} images ({cov:.0%}).")
        for k in ("table_rows_without_image", "annotation_entries_without_image", "label_conflicts",
                  "malformed_entries", "non_numeric_targets"):
            if info.get(k):
                print(f"   {k.replace('_', ' ')}: {info[k]}")
                warns.append(f"{k}={info[k]}")
        if cov < LOW_COVERAGE:
            print("   LOW COVERAGE: this usually means the wrong column, path or regex.")
        n_unl = n - labelled
        if n_unl:
            a = ask_human(f"Unlabeled images: {n_unl} ({n_unl / n:.0%}) have no label. s = stop and fix the paths or "
                          f"columns / d = drop them from the manifest / k = keep them as unlabeled. Choose:",
                          {"s", "d", "k"})
            if a == "s":
                return "Stopped: fix the label paths, columns or regex and run image_setup again."
            if a == "d":
                keep = imgs["has_label"].values
                imgs = imgs[keep].reset_index(drop=True)
                if ctx["table"] is not None:
                    ctx = {"table": ctx["table"], "file_col": ctx["file_col"]}      # positions are rebuilt below
                    print("   (table-based group/order columns are matched against the remaining images)")
                n = len(imgs)
    if imgs.empty:
        return "No images left after dropping the unlabeled ones."

    # ---- classes ----
    classes = []
    if task in ("c", "m", "d", "s") and imgs["label"].notna().any():
        exploded = imgs["label"].dropna().str.split("|").explode()
        counts = exploded.value_counts()
        classes = sorted(counts.index.tolist())
        print(f"\nClasses ({len(counts)}): {counts.head(12).to_dict()}" + (" ..." if len(counts) > 12 else ""))
        small = counts[counts < MIN_CLASS]
        if len(small):
            print(f"   WARNING: {len(small)} class(es) have fewer than {MIN_CLASS} images: {small.head(8).to_dict()}")
            warns.append(f"small classes: {small.to_dict()}")
        if (counts == 1).any():
            print("   WARNING: a class with one image cannot be stratified across splits.")

    # ---- groups, order ----
    group, order, ordered, ginfo = build_group(imgs, ctx)
    imgs["group"] = group
    if order is not None:
        imgs["order"] = order

    # ---- model, size, split ----
    fam = FAMILIES[ask_human("Model family? p = pretrained network (ResNet, ViT, EfficientNet...) / y = YOLO or another "
                             "detector / s = custom network trained from scratch / o = other. Enter = p:",
                             {"p", "y", "s", "o", ""}) or "p"]
    size = _ask_int("Input size the model expects in pixels (e.g. 224), or Enter to decide later:", 0, 0, 4096) or None
    keep_split = None
    es = existing_split(imgs)
    if es is not None:
        a = ask_human("The folder already has train/val/test sub-folders. k = keep that split / r = re-split later "
                      "(recommended when duplicates or same-source images may cross splits). Choose:", {"k", "r"})
        keep_split = "keep" if a == "k" else "resplit"
        if a == "k":
            imgs["split_hint"] = es
    val = _ask_int("Validation share (percent). Enter = 15:", 15, 0, 40)
    test = _ask_int("Test share (percent). Enter = 15:", 15, 0, 40)

    # ---- privacy and context ----
    sensitive = ask_human("Do the images show people or faces, or contain medical or other personal data? (y/n)",
                          {"y", "n"}) == "y"
    allow_llm = False
    if not sensitive:
        allow_llm = ask_human("May a cloud LLM see sample images or summaries later? (y/n)", {"y", "n"}) == "y"
    desc = ask_human("One line describing the dataset (what the images show, what the label means), or Enter:")

    # ---- save ----
    stem = Path(root).name or "images"
    mp, cp = OUT / f"{stem}_manifest.csv", OUT / f"{stem}_image_config.json"
    imgs.drop(columns=[c for c in ("has_annotation",) if c in imgs.columns]).to_csv(mp, index=False)
    cfg = {"root": str(root), "task": TASK_NAMES[task], "label_info": info, "classes": classes, "group": ginfo,
           "time_ordered": ordered, "model_family": fam, "input_size": size, "val_pct": val, "test_pct": test,
           "existing_split": keep_split, "sensitive": sensitive, "allow_external_llm": allow_llm,
           "strip_metadata": sensitive, "domain": desc, "images": n, "labeled_images": int(imgs["has_label"].sum()),
           "special_files": len(special), "warnings": warns, "manifest": str(mp)}
    cp.write_text(json.dumps(cfg, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return (f"task={TASK_NAMES[task]}, images={n}, labeled={cfg['labeled_images']}, classes={len(classes)}, "
            f"group={ginfo.get('mode')}, groups={ginfo.get('n_groups', 0)}, family={fam}, sensitive={sensitive}\n"
            f"Manifest: {mp}\nConfig: {cp}")
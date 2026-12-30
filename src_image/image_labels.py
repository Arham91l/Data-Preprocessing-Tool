# =====================================================================
# IMAGE-3: find missing labels / masks / boxes and fill them with the human
# Needs: ask_human (IMAGE-0 cell). Optional: opencv-python (a desktop window to draw on)
# =====================================================================
import re
import sys
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageDraw
from langchain_core.tools import tool
from src_image.image_config import OUT_IMG_DIR as OUT, ask_human

BATCH = 12                   # images per numbered sheet when labelling classes
WIN_MAX = 1000               # largest side of the drawing window (coordinates are mapped back)
MIN_BOX = 2.0                # pixels
MIN_POLY_AREA = 4.0          # square pixels
PALETTE = [(0, 0, 255), (0, 170, 0), (255, 0, 0), (0, 170, 255), (255, 0, 255), (255, 170, 0),
           (128, 0, 128), (0, 128, 128), (128, 128, 0)]          # BGR for OpenCV



# ---------- showing images ----------
def _open_display(path):
    """
    Open an image safely for display and fully load its pixel data.

        Purpose:
            Avoid keeping a lazy file handle open while downstream plotting code uses
            the image.

        Args:
            path: Image file path.

        Returns:
            A loaded Pillow image suitable for display.

        Failure modes:
            Corrupt or unsupported files raise an image-loading error for the caller
            to handle.
    """
    # LOGIC / DESIGN INTUITION:
    # The image is fully loaded before its file handle closes. This avoids lazy-loading errors when
    # plotting or drawing later.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with Image.open(path) as im:
            im.load()
            im = ImageOps.exif_transpose(im)
            if im.mode in ("I", "F") or im.mode.startswith("I;"):
                a = np.asarray(im, dtype=np.float64)
                lo, hi = a.min(), a.max()
                im = Image.fromarray(((a - lo) / (hi - lo) * 255 if hi > lo else np.zeros_like(a)).astype(np.uint8))
            elif im.mode not in ("L", "RGB"):
                im = im.convert("RGB")
            return im.copy()


def numbered_sheet(paths, fname, show):
    """
    Create a numbered contact sheet for human annotation or review.

        Purpose:
            Let a reviewer refer to images by stable 1-based positions instead of
            repeatedly copying long filenames.

        Args:
            paths: Ordered image paths.
            fname: Destination contact-sheet path.
            show: Whether to display the generated sheet.

        Returns:
            No data result; saves and optionally displays the sheet.

        Important:
            The caller must preserve the exact `paths` order so a selected number
            maps back to the intended image. Handle empty input and per-image failures.
    """
    # LOGIC / DESIGN INTUITION:
    # A numbered contact sheet maps visual items to stable 1-based indices. The calling code must
    # preserve the exact path ordering because the human's number is meaningful only relative to that
    # ordering.
    n = len(paths)
    # WHY: cap the contact sheet at six columns for readability, while using fewer columns when there are fewer images.
    ncols = min(6, n)
    fig, axes = plt.subplots(math.ceil(n / ncols), ncols, figsize=(ncols * 2.4, math.ceil(n / ncols) * 2.6),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, (ax, p) in enumerate(zip(axes.ravel(), paths), start=1):
        try:
            im = _open_display(p)
            im.thumbnail((200, 200))
            ax.imshow(im, cmap="gray" if im.mode == "L" else None)
        except Exception:
            pass
        ax.set_title(str(k), fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fname, dpi=90)
    if show:
        plt.show()
    plt.close(fig)


def show_for_typing(path, w, h):
    """
    Display one image with axes mapped to its original pixel coordinates.

        Purpose:
            Help a human enter bounding-box or polygon coordinates accurately.

        Args:
            path: Image path.
            w: Original image width in pixels.
            h: Original image height in pixels.

        Returns:
            No data result; displays the image with a pixel-coordinate grid.

        Assumptions:
            The supplied dimensions must describe the same image. The displayed
            thumbnail is scaled, while `extent` maps the axes to original coordinates.
    """
    # LOGIC / DESIGN INTUITION:
    # The extent maps the displayed image onto original pixel coordinates. Pixel origin is at the top-
    # left, x increases rightward, and y increases downward; the display thumbnail is not the
    # coordinate source of truth.
    im = _open_display(path)
    im.thumbnail((900, 900))
    # WHY: preserve the image aspect ratio at a nominal width of 7 inches; max(3.0, ...) prevents a very short figure and max(w,1) avoids division by zero.
    fig, ax = plt.subplots(figsize=(7, max(3.0, 7 * h / max(w, 1))))
    ax.imshow(im, extent=(0, w, h, 0), cmap="gray" if im.mode == "L" else None)
    ax.grid(alpha=0.35)
    ax.set_title(f"{Path(path).name} ({w}x{h} px; the axes are pixels)", fontsize=9)
    plt.show()


# ---------- classes and parsing ----------
def resolve_class(tok, classes, rejected=None):
    """
    Resolve a user token to an existing class or approve a new class.

        Purpose:
            Maintain one canonical class vocabulary for manually entered annotations.

        Args:
            tok: Class name or 1-based class number.
            classes: Mutable list of known class names.
            rejected: Optional mutable set of names previously rejected.

        Returns:
            Canonical class name, newly approved class name, or None if unresolved/rejected.

        Side effects:
            May prompt the human, append to `classes`, and update `rejected`.
            The caller owns these shared mutable objects.

        Test:
            Cover case-insensitive names, valid/invalid numbers, empty input,
            accepted new names, and repeated rejected names.
    """
    # LOGIC / DESIGN INTUITION:
    # Class resolution is case-insensitive but returns the canonical spelling already stored in the
    # class list. Numeric inputs are human-facing 1-based positions, converted to Python's 0-based
    # indexing by subtracting one.
    t = tok.strip()
    if not t:
        return None
    for c in classes:
        if c.lower() == t.lower():
            return c
    if t.isdigit() and 1 <= int(t) <= len(classes):
        return classes[int(t) - 1]
    if rejected is not None and t.lower() in rejected:
        return None
    if ask_human(f"New class: '{t}' is not in {classes}. Add it? (y/n)", {"y", "n"}) == "y":
        classes.append(t)
        return t
    if rejected is not None:
        rejected.add(t.lower())
    return None


def parse_assign(text, n):
    """
    Parse compact contact-sheet assignments into image-index-to-class mappings.

        Purpose:
            Convert human instructions such as `1,2,5=cat; 3-4=dog; all=bird`
            into structured assignments that later code can validate and apply.

        Args:
            text: Semicolon-separated assignment expressions.
            n: Number of images in the sheet; accepted indices are 1 through n.

        Returns:
            (out, errs): dictionary of valid 1-based indices to label strings and
            a list of parsing/range errors.

        Important:
            Later instructions overwrite earlier assignments for the same index.
            This function parses syntax only; class names must be validated separately.

        Test:
            Include all, single indices, ranges, overlapping assignments, reversed
            ranges, empty labels, malformed tokens, and out-of-range values.
    """
    # LOGIC / DESIGN INTUITION:
    # The parser turns a compact human language into explicit index-to-label assignments. Sets
    # deduplicate repeated indices; range endpoints use b+1 because Python range excludes its stop.
    # Assignments are applied in input order, so later entries overwrite earlier ones.
    out, errs = {}, []
    for part in [p.strip() for p in text.split(";") if p.strip()]:
        lhs, eq, rhs = part.partition("=")
        if not eq or not rhs.strip():
            errs.append(f"'{part}': use numbers=label")
            continue
        idx = set()
        for tok in [t.strip() for t in lhs.split(",") if t.strip()]:
            if tok.lower() == "all":
                idx |= set(range(1, n + 1))
            elif re.fullmatch(r"\d+-\d+", tok):
                a, b = map(int, tok.split("-"))
    # WHY: range excludes its stop value; b+1 makes the human-entered range inclusive.
                idx |= set(range(a, b + 1))
            elif tok.isdigit():
                idx.add(int(tok))
            else:
                errs.append(f"'{tok}' is not a number or a range")
        bad = {i for i in idx if not 1 <= i <= n}
        if bad:
            errs.append(f"numbers out of range 1-{n}: {sorted(bad)}")
        for i in idx - bad:
            out[i] = rhs.strip()
    return out, errs


def clean_box(b, w, h):
    """
    Normalize and validate a rectangular bounding box in image-pixel coordinates.

        Purpose:
            Ensure boxes have ordered corners, lie within the image, and exceed the
            configured minimum width and height.

        Args:
            b: Four coordinates [x1, y1, x2, y2].
            w: Image width in pixels.
            h: Image height in pixels.

        Returns:
            Rounded [x1, y1, x2, y2] coordinates, or None when the clipped box is too small.

        Assumptions and risks:
            Input must contain four finite numeric values and positive image dimensions.
            Sorting coordinates repairs reversed corners but cannot determine whether
            the user's intended corner pairing was correct.

        Test:
            Include reversed corners, out-of-bounds boxes, zero-area boxes, NaN/inf,
            and boxes exactly at the MIN_BOX boundary.
    """
    # LOGIC / DESIGN INTUITION:
    # A box is represented by two opposite corners. Sorting each axis independently enforces x1≤x2 and
    # y1≤y2; clipping constrains coordinates to [0,w]×[0,h]. Width and height are differences of
    # coordinates, so a box is rejected if either dimension is below MIN_BOX.
    x1, y1, x2, y2 = [float(v) for v in b]
    # WHY: order each axis independently so width=x2-x1 and height=y2-y1 are non-negative.
    x1, x2 = sorted((x1, x2))
    # WHY: order each axis independently so width=x2-x1 and height=y2-y1 are non-negative.
    y1, y2 = sorted((y1, y2))
    # WHY: clamp left/top coordinates to zero; max chooses the larger value, preventing negative pixels.
    x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
    if x2 - x1 < MIN_BOX or y2 - y1 < MIN_BOX:
        return None
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def clean_poly(pts, w, h):
    """
    Clip and validate polygon vertices in image-pixel coordinates.

        Purpose:
            Keep vertices within image boundaries and reject polygons with too few
            points or insufficient signed area magnitude.

        Args:
            pts: Ordered sequence of [x, y] vertices.
            w: Image width in pixels.
            h: Image height in pixels.

        Returns:
            Rounded polygon vertices, or None when the polygon fails basic validation.

        Algorithm and limitations:
            Uses the Shoelace formula; absolute area makes the result independent of
            clockwise/counterclockwise order. This basic check does not detect every
            self-intersection, duplicate-vertex, or clipping-topology problem.

        Test:
            Include triangles, reversed winding, collinear points, repeated points,
            self-intersections, and vertices outside the image.
    """
    # LOGIC / DESIGN INTUITION:
    # The Shoelace formula computes signed polygon area: A = 1/2 Σ(x_i y_{i+1} − x_{i+1} y_i),
    # including the closing edge from the last vertex to the first. The sign depends on vertex order,
    # so abs(area) tests geometric area independent of clockwise/counter-clockwise orientation.
    # WHY: clamp each x/y coordinate into the image interval: max applies the lower bound, then min applies the upper bound.
    pts = [[min(max(float(x), 0.0), float(w)), min(max(float(y), 0.0), float(h))] for x, y in pts]
    if len(pts) < 3:
        return None
    # MATH: Shoelace signed area = 1/2 Σ(x_i*y_(i+1) - x_(i+1)*y_i); the paired points are polygon edges.
    area = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1])) / 2
    # WHY: abs() ignores clockwise/counter-clockwise sign; area magnitude is the geometric size.
    return [[round(x, 1), round(y, 1)] for x, y in pts] if abs(area) >= MIN_POLY_AREA else None


def parse_shapes(text, mode, classes, w, h):
    """
    Parse typed box or polygon annotations and validate their class/geometry fields.

        Purpose:
            Convert a human-readable annotation expression into normalized shape records.

        Args:
            text: User-entered shape expression.
            mode: Expected geometry type (box or polygon).
            classes: Allowed class names.
            w: Image width.
            h: Image height.

        Returns:
            Parsed valid shapes and parsing errors in the implementation's format.

        Assumptions:
            Coordinate syntax and separators must be documented to the annotator.
            Class resolution and geometry validation should reject malformed records.

        Test:
            Include valid boxes/polygons, unknown classes, malformed coordinates,
            mixed geometry types, and out-of-bounds points.
    """
    # LOGIC / DESIGN INTUITION:
    # Shape parsing converts user-entered geometry into a canonical internal representation. Validate
    # coordinates and class references before writing annotations so invalid geometry cannot propagate
    # to training labels.
    shapes, errs = [], []
    for part in [p.strip() for p in text.split(";") if p.strip()]:
        tok, colon, rest = part.partition(":")
        if not colon:
            errs.append(f"'{part}': use class:coordinates")
            continue
        cls = resolve_class(tok, classes)
        if cls is None:
            errs.append(f"'{part}': unknown class '{tok.strip()}'")
            continue
        try:
            nums = [float(x) for x in re.split(r"[,\s]+", rest.strip()) if x]
        except ValueError:
            errs.append(f"'{part}': coordinates must be numbers")
            continue
        if mode == "box":
            if len(nums) != 4:
                errs.append(f"'{part}': a box needs 4 numbers x1,y1,x2,y2")
                continue
            b = clean_box(nums, w, h)
            if b is None:
                errs.append(f"'{part}': the box is empty or outside the {w}x{h} image")
            else:
                shapes.append({"cls": cls, "box": b})
        else:
            if len(nums) < 6 or len(nums) % 2:
                errs.append(f"'{part}': a polygon needs at least 3 points (x,y pairs)")
                continue
            p = clean_poly(list(zip(nums[0::2], nums[1::2])), w, h)
            if p is None:
                errs.append(f"'{part}': the polygon is too small")
            else:
                shapes.append({"cls": cls, "poly": p})
    return shapes, errs


# ---------- storing annotations ----------
def load_records(jl):
    """
    Load previously saved annotation records from a JSON Lines file.

        Purpose:
            Support resumable annotation sessions by restoring completed per-image records.

        Args:
            jl: JSONL file path.

        Returns:
            Mapping/collection of records in the structure expected by the annotation stage.

        Failure modes:
            Handle missing files as an empty store if intended; malformed JSON lines
            should be reported with line context rather than silently corrupting state.

        Test:
            Include missing, empty, valid, and partially corrupted JSONL files.
    """
    # LOGIC / DESIGN INTUITION:
    # Persisted records are loaded into a consistent structure so annotation can resume. Defensive
    # parsing should distinguish a missing file from a malformed or partially written file.
    recs = {}
    if jl.exists():
        for line in jl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["rel"]] = r
    return recs


def append_record(jl, rec):
    """
    Append one annotation record to a JSON Lines file.

        Purpose:
            Persist each completed annotation incrementally so progress survives
            interruption and can be resumed.

        Args:
            jl: Destination JSONL path.
            rec: JSON-serializable annotation record.

        Returns:
            No explicit value; appends one serialized record and newline.

        Side effects:
            Writes to disk. Consider atomicity, duplicate record handling, and
            concurrent writers if this is used outside a single-user workflow.

        Test:
            Verify one record per line, Unicode preservation, and reload compatibility.
    """
    # LOGIC / DESIGN INTUITION:
    # Appending records supports incremental progress and recovery. Use a stable image identifier and
    # avoid duplicate appends so restarting the annotation session does not create duplicate labels.
    with open(jl, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def write_yolo(store, rel, shapes, classes, w, h):
    """
    Export validated shapes to YOLO text annotation format.

        Purpose:
            Convert pixel-coordinate boxes or polygons into the normalized
            class-index representation expected by the selected YOLO variant.

        Args:
            store: Output root directory.
            rel: Image relative path used to derive the label-file path.
            shapes: Validated shape records.
            classes: Ordered class vocabulary.
            w: Image width.
            h: Image height.

        Returns:
            Output path/status as implemented.

        Side effects and risks:
            Creates directories and writes/overwrites a label file. Confirm coordinate
            normalization, class-index order, and segmentation format version.

        Test:
            Round-trip known boxes/polygons and verify boundary coordinates.
    """
    # LOGIC / DESIGN INTUITION:
    # YOLO detection labels use normalized center coordinates and dimensions: cx=(x1+x2)/(2w),
    # cy=(y1+y2)/(2h), bw=(x2−x1)/w, bh=(y2−y1)/h. Normalization makes labels independent of image
    # resolution.
    p = store / "yolo" / Path(rel).with_suffix(".txt")
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for s in shapes:
        x1, y1, x2, y2 = s["box"]
        lines.append(f"{classes.index(s['cls'])} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                     f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    p.write_text("\n".join(lines) + ("\n" if lines else ""))
    return str(p)


def write_mask(store, rel, shapes, classes, w, h):
    """
    Rasterize polygon annotations into a segmentation mask file.

        Purpose:
            Convert vector polygon shapes into a per-pixel class-ID image.

        Args:
            store: Output root directory.
            rel: Source image relative path.
            shapes: Validated polygon records.
            classes: Ordered class vocabulary.
            w: Output mask width.
            h: Output mask height.

        Returns:
            Output path/status as implemented.

        Side effects:
            Creates directories and writes a mask. Pixel value conventions (background
            and class IDs) must match downstream training code.

        Test:
            Verify dimensions, class IDs, overlapping polygons, and empty annotations.
    """
    # LOGIC / DESIGN INTUITION:
    # A segmentation mask stores class IDs at pixel locations. The output dtype must represent the
    # largest class ID, and background/ignore values must follow the dataset's convention.
    base = store / "masks" / Path(rel).with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    m = Image.new("L", (w, h), 0)                         # 0 = background, class number + 1 elsewhere
    d = ImageDraw.Draw(m)
    for s in shapes:
        d.polygon([tuple(p) for p in s["poly"]], fill=classes.index(s["cls"]) + 1)
    png = str(base) + ".png"
    m.save(png)
    Path(str(base) + ".json").write_text(json.dumps(shapes))
    return png


def import_fill(csv_path, df, task, classes, recs, jl):
    """
    Import externally prepared label assignments from a CSV file.

        Purpose:
            Provide a batch alternative to manually annotating each image in the UI.

        Args:
            csv_path: CSV containing image references and labels.
            df: Current image manifest.
            task: Dataset task.
            classes: Mutable known class list.
            recs: Existing annotation records.
            jl: JSONL annotation store.

        Returns:
            Import summary/counts in the implementation's format.

        Side effects:
            Reads a CSV, may update class/record state, and appends accepted records.
            Validate duplicate rows, unknown images, class names, and task-specific formats.

        Test:
            Include valid rows, unknown paths, duplicate paths, blank labels, and new classes.
    """
    # LOGIC / DESIGN INTUITION:
    # Imported labels are matched by stable image identity rather than row order. Validate class names
    # and annotation geometry before accepting bulk imports.
    t = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    known, rejected, ok, bad = set(df["rel"]), set(), 0, 0
    for rel, lab in zip(t["rel"], t["label"]):
        lab = lab.strip()
        if not lab:
            continue
        parts = [p.strip() for p in lab.split("|") if p.strip()] if task == "multilabel" else [lab]
        got = [resolve_class(p, classes, rejected) for p in parts]
        if rel not in known or any(g is None for g in got):
            bad += 1
            continue
        rec = {"rel": rel, "task": task, "label": "|".join(sorted(set(got))), "source": "csv"}
        append_record(jl, rec)
        recs[rel] = rec
        ok += 1
    return ok, bad


# ---------- annotators ----------
def annotate_typed(path, mode, classes, w, h, show):
    """
    Collect box or polygon annotations through typed pixel coordinates.

        Purpose:
            Provide a terminal-based annotation path when an interactive drawing
            backend is unavailable.

        Args:
            path: Image being annotated.
            mode: Box or polygon annotation mode.
            classes: Available class vocabulary.
            w: Original image width.
            h: Original image height.
            show: Whether to display a coordinate reference image.

        Returns:
            Annotation result with status and validated shapes.

        Side effects:
            Prompts the human and may display a figure. Validate all entered geometry
            before returning it to the pipeline.

        Test:
            Cover done, skip, quit, no-object, malformed input, and multiple shapes.
    """
    # LOGIC / DESIGN INTUITION:
    # Typed coordinates are useful for precise/reproducible annotations. The input should be validated
    # and interpreted in the original image coordinate system, not the resized preview coordinate
    # system.
    if show:
        show_for_typing(path, w, h)
    name = Path(path).name
    q = (f"Boxes for {name} ({w}x{h} px) as class:x1,y1,x2,y2 separated by ';' / none = no objects / skip / quit. Choose:"
         if mode == "box" else
         f"Polygons for {name} ({w}x{h} px) as class:x1,y1 x2,y2 x3,y3 ... separated by ';' / none = no objects / "
         f"skip / quit. Choose:")
    while True:
        a = ask_human(q)
        low = a.strip().lower()
        if low in ("quit", "q"):
            return {"status": "quit"}
        if low in ("skip", "s", ""):
            return {"status": "skip"}
        if low == "none":
            return {"status": "none", "shapes": []}
        shapes, errs = parse_shapes(a, mode, classes, w, h)
        for e in errs:
            print("   " + e)
        if shapes and not errs:
            return {"status": "done", "shapes": shapes}
        print("   nothing was applied: fix the line and try again")


def annotate_opencv(path, mode, classes, w, h):
    """
    Collect annotations using an OpenCV interactive drawing window.

        Purpose:
            Provide mouse-driven box or polygon annotation for environments with
            a working OpenCV GUI backend.

        Args:
            path: Image being annotated.
            mode: Box or polygon mode.
            classes: Available class vocabulary.
            w: Original image width.
            h: Original image height.

        Returns:
            Annotation status and validated shapes.

        Side effects:
            Opens a GUI window and processes mouse/keyboard events. Ensure windows
            are closed on normal completion and exceptions.

        Risks and tests:
            Validate image decode, display scaling, coordinate rescaling, cancel/quit
            behaviour, and GUI-unavailable fallback.
    """
    # LOGIC / DESIGN INTUITION:
    # The drawing interface maps mouse coordinates from the displayed/resized image back to original-
    # image coordinates. Scale factors must be applied consistently to x and y; otherwise annotations
    # shift or stretch.
    import cv2
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("cannot decode the image")
    # MATH: scale = min(1, max_display_side / longest_original_side); never enlarge (scale<=1), and shrink only when needed.
    s = min(1.0, WIN_MAX / max(w, h))
    # WHY: max(1, ...) prevents a zero-pixel dimension after integer rounding of a very small resized image.
    base = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img
    win = f"annotate: {Path(path).name}"
    st = {"shapes": [], "cur": [], "drag": None, "cls": 0, "pos": (0, 0)}

    def close_poly():
        """
        Finalize the polygon currently being drawn in the OpenCV annotation state.

            Purpose:
                Close and store the current polygon only when it has enough vertices.

            Returns:
                No explicit value; updates the shared annotation state.

            Assumptions:
                Uses the enclosing annotation state. A polygon with fewer than three
                points should not be committed.
        """
        if len(st["cur"]) >= 3:
            st["shapes"].append({"cls": st["cls"], "pts": list(st["cur"])})
        st["cur"].clear()

    def on_mouse(event, x, y, flags, param):
        """
        Handle mouse events for interactive box or polygon annotation.

            Purpose:
                Translate GUI mouse actions into annotation geometry in the shared state.

            Args:
                event: OpenCV mouse event code.
                x: Mouse x-coordinate in displayed-image space.
                y: Mouse y-coordinate in displayed-image space.
                flags: OpenCV event flags.
                param: Additional callback state supplied by OpenCV.

            Returns:
                No explicit value; updates the enclosing annotation state.

            Risks:
                Coordinate scaling and event ordering must be consistent. Test clicks,
                drags, polygon vertex placement, and window boundary behaviour.
        """
        st["pos"] = (x, y)
        if mode == "box":
            if event == cv2.EVENT_LBUTTONDOWN:
                st["drag"] = (x, y)
            elif event == cv2.EVENT_LBUTTONUP and st["drag"] is not None:
                x0, y0 = st["drag"]
                st["drag"] = None
                if abs(x - x0) >= 3 and abs(y - y0) >= 3:
                    st["shapes"].append({"cls": st["cls"], "pts": [(x0, y0), (x, y)]})
        elif event == cv2.EVENT_LBUTTONDOWN:
            st["cur"].append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            close_poly()

    col = lambda ci: PALETTE[ci % len(PALETTE)]
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    status = "skip"
    try:
        while True:
            fr = base.copy()
            for sh in st["shapes"]:
                pts = np.array(sh["pts"], np.int32)
                if mode == "box":
                    cv2.rectangle(fr, tuple(int(v) for v in pts[0]), tuple(int(v) for v in pts[1]), col(sh["cls"]), 2)
                else:
                    cv2.polylines(fr, [pts], True, col(sh["cls"]), 2)
                cv2.putText(fr, classes[sh["cls"]], tuple(int(v) for v in pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            col(sh["cls"]), 1)
            if mode == "box" and st["drag"] is not None:
                cv2.rectangle(fr, st["drag"], st["pos"], col(st["cls"]), 1)
            if st["cur"]:
                cv2.polylines(fr, [np.array(st["cur"] + [st["pos"]], np.int32)], False, col(st["cls"]), 1)
            hud = (f"class [{st['cls'] + 1}] {classes[st['cls']]} | " +
                   ("drag = box" if mode == "box" else "click = point, right-click or z = close") +
                   " | u undo, c clear, a new class, Enter done, n none, s skip, q quit")
            cv2.rectangle(fr, (0, 0), (fr.shape[1], 18), (0, 0, 0), -1)
            cv2.putText(fr, hud, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.imshow(win, fr)
            k = cv2.waitKey(20) & 0xFF
            try:
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
            if k in (13, 32):
                close_poly()
                if st["shapes"]:
                    status = "done"
                    break
                print("   nothing drawn yet (n = no objects, s = skip)")
            elif k == ord("n"):
                status = "none"
                break
            elif k == ord("s"):
                break
            elif k in (27, ord("q")):
                status = "quit"
                break
            elif k == ord("u"):
                if st["cur"]:
                    st["cur"].pop()
                elif st["shapes"]:
                    st["shapes"].pop()
            elif k == ord("c"):
                st["shapes"].clear()
                st["cur"].clear()
            elif k == ord("z"):
                close_poly()
            elif k == ord("a"):
                nm = ask_human("New class name:")
                if nm:
                    if nm not in classes:
                        classes.append(nm)
                    st["cls"] = classes.index(nm)
            elif ord("1") <= k <= ord("9") and k - ord("1") < len(classes):
                st["cls"] = k - ord("1")
            elif k in (ord("["), ord("]")):
                st["cls"] = (st["cls"] + (1 if k == ord("]") else -1)) % len(classes)
    finally:
        try:
            cv2.destroyWindow(win)
            cv2.waitKey(1)
        except Exception:
            pass
    if status == "done":
        out = []
        for sh in st["shapes"]:
            pts = [(x / s, y / s) for x, y in sh["pts"]]
            if mode == "box":
                b = clean_box([pts[0][0], pts[0][1], pts[1][0], pts[1][1]], w, h)
                if b:
                    out.append({"cls": classes[sh["cls"]], "box": b})
            else:
                p = clean_poly(pts, w, h)
                if p:
                    out.append({"cls": classes[sh["cls"]], "poly": p})
        return {"status": "done", "shapes": out} if out else {"status": "skip"}
    return {"status": status, "shapes": []}


def pick_backend(pref):
    """
    Choose the annotation interaction backend.

        Purpose:
            Select typed-coordinate or OpenCV drawing input based on user preference
            and the runtime's GUI capabilities.

        Args:
            pref: Explicit preference or automatic-selection value.

        Returns:
            Backend name used by the annotation dispatcher.

        Assumptions:
            Environment detection is a heuristic; a GUI may be installed but unusable.
            The caller should retain a fallback path.
    """
    # LOGIC / DESIGN INTUITION:
    # Backend selection chooses the available annotation interface based on user preference and
    # installed capabilities. A fallback should be explicit so users know whether they are using a GUI
    # or typed input.
    if pref in ("opencv", "typed"):
        return pref
    if "google.colab" in sys.modules:
        return "typed"
    try:
        import cv2
        m = re.search(r"GUI:\s+(\S+)", cv2.getBuildInformation())
        return "opencv" if m and m.group(1).upper() != "NONE" else "typed"
    except Exception:
        return "typed"


def annotate(path, mode, classes, state, w, h, show):
    """
    Dispatch one image to the selected annotation backend with fallback.

        Purpose:
            Hide backend-specific details from the main annotation workflow.

        Args:
            path: Image path.
            mode: Box or polygon mode.
            classes: Class vocabulary.
            state: Mutable backend/session state.
            w: Original image width.
            h: Original image height.
            show: Whether to show coordinate guidance in typed mode.

        Returns:
            Annotation status and validated shapes.

        Side effects:
            May open a GUI or prompt for typed input; updates backend state if GUI
            execution fails and fallback is selected.
    """
    # LOGIC / DESIGN INTUITION:
    # This dispatches to the selected annotation backend while keeping the output schema consistent.
    # Backend-specific interaction should not leak into downstream consumers.
    if state["backend"] == "opencv":
        try:
            return annotate_opencv(path, mode, classes, w, h)
        except Exception as e:
            print(f"   the drawing window is unavailable ({type(e).__name__}: {str(e)[:80]}). "
                  f"Switching to typed coordinates.")
            state["backend"] = "typed"
    return annotate_typed(path, mode, classes, w, h, show)


def size_of(row):
    """
    Return the image dimensions from a manifest row, with file-based fallback.

        Purpose:
            Reuse cached width/height metadata when available and avoid reopening images.

        Args:
            row: Manifest row containing width/height and possibly a clean image path.

        Returns:
            (width, height) as integers.

        Failure modes:
            Missing or invalid metadata triggers an image read; unreadable paths should
            surface a clear error to the caller.
    """
    # LOGIC / DESIGN INTUITION:
    # Image dimensions are read from manifest metadata when available to avoid reopening files;
    # fallback reading handles missing metadata. The returned width/height must correspond to the
    # original image.
    try:
        return int(row["width"]), int(row["height"])
    except (KeyError, TypeError, ValueError):
        return _open_display(row["clean_path"]).size


# =====================================================================
# THE TOOL
# =====================================================================
@tool
def image_labels(config_path: str, annotator: str = "auto", fill_csv: str = "", max_images: int = 0,
                 show: bool = True) -> str:
    """
    Complete missing image labels or object annotations and persist the results.

        Purpose:
            Orchestrate human completion of classification, multi-label, detection,
            or segmentation annotations using contact sheets, CSV import, typed
            coordinates, or an OpenCV drawing interface.

        Args:
            config_path: Configuration from the previous image-processing stage.
            annotator: Preferred interaction backend or automatic selection.
            fill_csv: Optional CSV path for batch label import.
            max_images: Optional cap on the number of images processed in this run.
            show: Whether to display review/coordinate figures.

        Returns:
            Status text with updated manifest, annotation, and configuration locations.

        Side effects:
            Reads/writes manifests, JSONL records, YOLO files, and mask files.
            Progress is persisted incrementally for resumption.

        Engineering checks:
            Preserve annotation provenance, validate class IDs and geometry, make
            reruns idempotent, and ensure partial failures do not lose completed work.
    """
    # LOGIC / DESIGN INTUITION:
    # This is the annotation-stage orchestrator. It coordinates import, human annotation, validation,
    # incremental persistence, and configuration updates; individual helpers should own the format-
    # specific details.
    cfg = json.loads(Path(config_path).read_text())
    task = cfg["task"]
    if task not in ("classification", "multilabel", "detection", "segmentation"):
        return f"Task '{task}' has no labels to complete."
    df = pd.read_csv(cfg["manifest"], keep_default_na=False, na_values=[""])
    stem = Path(cfg["manifest"]).stem
    for suf in ("_manifest_quality", "_manifest_clean", "_manifest"):
        stem = stem.replace(suf, "")
    store = OUT / stem / "labels"
    (store / "yolo").mkdir(parents=True, exist_ok=True)
    (store / "masks").mkdir(parents=True, exist_ok=True)
    jl = store / "annotations_user.jsonl"
    recs = load_records(jl)

    for c in ("label", "ann_ref", "label_source"):
        if c not in df.columns:
            df[c] = None
        df[c] = df[c].astype(object)
    if "clean_path" not in df.columns:
        df["clean_path"] = df["path"]
    if "n_objects" not in df.columns:
        df["n_objects"] = np.nan
    df["has_label"] = (df["has_label"].astype(str).str.lower().isin(["true", "1"]) if "has_label" in df.columns
                       else df["label"].notna())
    df.loc[df["label"].notna() & df["label_source"].isna(), "label_source"] = "original"
    classes = list(cfg.get("classes") or [])
    for lab in df["label"].dropna().astype(str).str.split("|").explode():
        if lab and lab not in classes:
            classes.append(lab)

    if fill_csv:
        if task in ("classification", "multilabel"):
            ok, bad = import_fill(fill_csv, df, task, classes, recs, jl)
            print(f"Imported {ok} label(s) from {fill_csv}" + (f"; {bad} row(s) skipped (unknown file or class)" if bad else ""))
        else:
            print("   fill_csv only applies to classification and multi-label.")

    # ---- 1. what is missing ----
    isdone = df["rel"].isin(recs)
    if task in ("classification", "multilabel"):
        miss = (df["label"].isna() | (df["label"].astype(str).str.strip() == "")) & ~df["has_label"]
    else:
        miss = ~df["has_label"]
    miss = miss & ~isdone
    n, n_miss = len(df), int(miss.sum())
    what = {"classification": "label", "multilabel": "label set", "detection": "annotation", "segmentation": "mask"}[task]
    # WHY: denominator floor of 1 avoids division by zero when the manifest contains no images.
    print(f"\nTask: {task}. Images: {n}. Without a {what}: {n_miss} ({n_miss / max(n, 1):.0%}); "
          f"already filled in earlier sessions: {int(isdone.sum())}.")

    todo, drop = miss.copy(), pd.Series(False, index=df.index)
    if n_miss:
        opts = {"a", "d", "k", "s"} | ({"l"} if task in ("classification", "multilabel") else set()) \
            | ({"v"} if task == "multilabel" else set())
        menu = (f"Missing annotations: {n_miss} of {n} images ({n_miss / n:.0%}) have no {what}. a = fill them in now"
                + (" / l = export a CSV to fill, then re-run with fill_csv=" if "l" in opts else "")
                + (" / v = they really have no label (keep as empty)" if "v" in opts else "")
                + " / d = drop these images / k = keep them unlabeled (excluded later) / s = stop. Choose:")
        action = ask_human(menu, opts)
        if action == "s":
            return "Stopped: nothing changed."
        if action == "l":
            p = store / "missing_labels.csv"
            pd.DataFrame({"rel": df.loc[miss, "rel"], "path": df.loc[miss, "path"], "label": ""}).to_csv(p, index=False)
            return (f"Exported {n_miss} images to {p}. Fill the 'label' column (multi-label: cat|dog) and run "
                    f"image_labels again with fill_csv='{p}'.")
        if action == "d":
            drop |= miss
            todo[:] = False
        elif action == "k":
            todo[:] = False
        elif action == "v":
            df.loc[miss, "has_label"] = True
            df.loc[miss, "label_source"] = "no-label"
            todo[:] = False
    if task == "detection":
        empt = df["has_label"] & (pd.to_numeric(df["n_objects"], errors="coerce") == 0) & ~isdone
        if empt.any() and ask_human(f"No-box images: {int(empt.sum())} image(s) are annotated with zero boxes. "
                                    f"e = they really contain no objects (keep as empty) / r = review them and draw "
                                    f"boxes. Choose:", {"e", "r"}) == "r":
            todo |= empt

    # ---- 2. fill in ----
    todo_idx = list(df.index[todo])
    if max_images:
        todo_idx = todo_idx[:max_images]
    done_now, quit_flag = 0, False
    if todo_idx and task in ("classification", "multilabel"):
        for a0 in range(0, len(todo_idx), BATCH):
            chunk = todo_idx[a0:a0 + BATCH]
            numbered_sheet([df.at[i, "clean_path"] for i in chunk], store / f"sheet_{a0 // BATCH:03d}.png", show)
            while True:
                listing = ", ".join(f"{k + 1}={c}" for k, c in enumerate(classes)) or "none yet: type a name"
                txt = ask_human(f"Label images {a0 + 1}-{a0 + len(chunk)} of {len(todo_idx)}. Classes: {listing}. "
                                f"Type '1,2,5=cat; 3-4=dog' (multi-label '1=cat|dog'), all=NAME, Enter = skip this "
                                f"sheet, q = quit:")
                low = txt.strip().lower()
                if low in ("q", "quit"):
                    quit_flag = True
                    break
                if not low:
                    break
                assign, errs = parse_assign(txt, len(chunk))
                labels, rejected = {}, set()
                for k, rhs in assign.items():
                    parts = rhs.split("|") if task == "multilabel" else [rhs]
                    got = [resolve_class(p, classes, rejected) for p in parts]
                    if any(g is None for g in got):
                        errs.append(f"image {k}: unknown class in '{rhs}'")
                    else:
                        labels[k] = "|".join(sorted(set(got)))
                if errs:
                    for e in errs:
                        print("   " + e)
                    print("   nothing was applied: fix the line and try again")
                    continue
                for k, lab in labels.items():
                    rec = {"rel": df.at[chunk[k - 1], "rel"], "task": task, "label": lab, "source": "human"}
                    append_record(jl, rec)
                    recs[rec["rel"]] = rec
                    done_now += 1
                break
            if quit_flag:
                break
    elif todo_idx:
        mode = "box" if task == "detection" else "poly"
        if not classes:
            raw = ask_human("Class names for the objects, comma-separated (you can add more later):")
            classes.extend(c.strip() for c in raw.split(",") if c.strip() and c.strip() not in classes)
        if not classes:
            return "No classes defined: stopped."
        state = {"backend": pick_backend(annotator)}
        print(f"Annotator: {state['backend']} ({len(todo_idx)} image(s) to do).")
        for i in todo_idx:
            row = df.loc[i]
            w, h = size_of(row)
            res = annotate(row["clean_path"], mode, classes, state, w, h, show)
            if res["status"] == "quit":
                break
            if res["status"] == "skip":
                continue
            shapes = res.get("shapes", [])
            ref = write_yolo(store, row["rel"], shapes, classes, w, h) if mode == "box" \
                else write_mask(store, row["rel"], shapes, classes, w, h)
            rec = {"rel": row["rel"], "task": task, "shapes": shapes, "ann_ref": ref, "source": "human"}
            append_record(jl, rec)
            recs[row["rel"]] = rec
            done_now += 1

    # ---- 3. merge everything recorded so far into the manifest ----
    by_rel = {r: i for i, r in enumerate(df["rel"])}
    for rel, rec in recs.items():
        i = by_rel.get(rel)
        if i is None:
            continue
        df.at[i, "has_label"] = True
        df.at[i, "label_source"] = rec.get("source", "human")
        if task in ("classification", "multilabel"):
            df.at[i, "label"] = rec["label"]
        else:
            shapes = rec.get("shapes", [])
            df.at[i, "n_objects"] = len(shapes)
            df.at[i, "ann_ref"] = rec.get("ann_ref", "")
            df.at[i, "label"] = "|".join(sorted({s["cls"] for s in shapes})) or None
    df = df[~drop].reset_index(drop=True)
    if task in ("classification", "multilabel"):
        still = int(((df["label"].isna() | (df["label"].astype(str).str.strip() == "")) & ~df["has_label"]).sum())
        counts = df["label"].dropna().astype(str).str.split("|").explode().value_counts()
        print(f"\nClass distribution now: {counts.to_dict()}")
    else:
        still = int((~df["has_label"]).sum())

    mp, cp = OUT / f"{stem}_manifest_labeled.csv", OUT / f"{stem}_image3_config.json"
    df.to_csv(mp, index=False)
    (store / "classes.txt").write_text("\n".join(classes) + "\n")
    cfg.update({"manifest": str(mp), "stage": "image3", "classes": classes, "images": len(df), "label_store": str(store),
                "labeled_by_human": len(recs), "still_missing": still, "dropped_unlabeled": int(drop.sum())})
    cp.write_text(json.dumps(cfg, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return (f"filled this session: {done_now}; all human annotations so far: {len(recs)}; still missing: {still}; "
            f"dropped: {int(drop.sum())}\nManifest: {mp}\nAnnotations: {store}\nClasses: {classes}\nConfig: {cp}")
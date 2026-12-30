# =====================================================================
# IMAGE-5: reshape + normalise for the pretrained model(s) you name, or for your own settings
# Needs: ask_human (IMAGE-0 cell). Input: the config written by image_split
# =====================================================================
import re
import json
import math
import warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from langchain_core.tools import tool
from src_image.image_config import OUT_IMG_DIR as OUT, ask_human

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = lambda x, **k: x

SPLITS = ("train", "val", "test")
STATS_MAX = 2000              # train images used when mean/std are computed from your data
MAX_TENSOR_GB = 2.0
R = getattr(Image, "Resampling", Image)
INTERP = {"bilinear": R.BILINEAR, "bicubic": R.BICUBIC, "lanczos": R.LANCZOS}
NEAREST = R.NEAREST



# ---------- the model table: name -> (size, resize shorter side to, mode, stats, interpolation) ----------
STATS = {"imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
         "half": ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),                          # -> range -1..1
         "clip": ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]),
         "raw": ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])}                            # only scale to 0..1
MODELS = {k: (224, 256, "crop", "imagenet", "bilinear")
          for k in ("resnet", "vgg", "densenet", "mobilenet", "regnet", "vit")}
MODELS.update({"inception": (299, 342, "crop", "imagenet", "bilinear"),
               "convnext": (224, 232, "crop", "imagenet", "bilinear"),
               "swin": (224, 232, "crop", "imagenet", "bicubic"),
               "vit_timm": (224, 248, "crop", "half", "bicubic"),
               "clip": (224, 224, "crop", "clip", "bicubic"),
               "yolo": (640, None, "pad", "raw", "bilinear")})
for b, (s, r) in {"b0": (224, 256), "b1": (240, 256), "b2": (288, 288), "b3": (300, 320), "b4": (380, 384),
                  "b5": (456, 456), "b6": (528, 528), "b7": (600, 600)}.items():
    MODELS[f"efficientnet_{b}"] = (s, r, "crop", "imagenet", "bicubic")
FILL = {"yolo": (114, 114, 114)}
ALIASES = {"vggnet": "vgg", "vgnet": "vgg", "resnext": "resnet", "wideresnet": "resnet"}


def resolve_model(raw):
    n = re.sub(r"[^a-z0-9_]", "", raw.lower())
    n = re.sub(r"^efficientnet_?(b\d)", r"efficientnet_\1", n)
    if n in MODELS:
        return n
    if n == "efficientnet":
        return "efficientnet_b0"
    for a, k in ALIASES.items():
        if n.startswith(a):
            return k
    for k in sorted(MODELS, key=len, reverse=True):
        if n.startswith(k):
            return k
    return None


def make_spec(name, size, mode, resize, interp, stats, color="RGB", fill=(0, 0, 0)):
    if isinstance(stats, str):
        mean, std = STATS[stats] if stats in STATS else ([0.0] * 3, [1.0] * 3)   # "dataset": filled in later
        norm = stats
    else:
        (mean, std), norm = stats, "custom"
    if color == "L" and len(mean) == 3:
        mean, std = [float(np.mean(mean))], [float(np.mean(std))]
    return dict(name=name, size=tuple(size), mode=mode, resize=resize, interp=interp, color=color,
                mean=list(mean), std=list(std), fill=tuple(fill), norm=norm)


def model_spec(key):
    size, resize, mode, stats, interp = MODELS[key]
    return make_spec(key, (size, size), mode, resize, interp, stats, fill=FILL.get(key, (0, 0, 0)))


# ---------- custom settings ----------
def parse_size(t):
    m = re.fullmatch(r"\s*(\d+)\s*(?:[xX*,]\s*(\d+))?\s*", t)
    if not m:
        return None
    w, h = int(m.group(1)), int(m.group(2) or m.group(1))
    return (w, h) if 8 <= w <= 4096 and 8 <= h <= 4096 else None


def parse_floats(t, k):
    try:
        v = [float(x) for x in re.split(r"[,\s]+", t.strip()) if x]
    except ValueError:
        return None
    return v if len(v) == k else None


def custom_spec(task):
    while True:
        size = parse_size(ask_human("Custom: output size in pixels, one number (square, e.g. 224) or WxH "
                                    "(e.g. 256x192):"))
        if size:
            break
        print("   use a number like 224 or 256x192")
    allowed = {"p", "s"} if task in ("detection", "segmentation") else {"c", "p", "s"}
    mode = {"c": "crop", "p": "pad", "s": "stretch"}[ask_human(
        "Resize mode? " + ("c = resize + center-crop / " if "c" in allowed else "") +
        "p = keep the shape and pad / s = stretch (ignore the shape). Choose:", allowed)]
    resize = None
    if mode == "crop":
        d = round(min(size) * 256 / 224)
        try:
            resize = int(ask_human(f"Resize the shorter side to (pixels) before cropping. Enter = {d}:") or d)
        except ValueError:
            resize = d
    color = "RGB" if ask_human("Colour? r = RGB (3 channels) / g = grayscale (1 channel). Choose:", {"r", "g"}) == "r" else "L"
    k = 3 if color == "RGB" else 1
    n = ask_human("Normalization? i = ImageNet mean/std / h = 0.5 and 0.5 (range -1..1) / n = only scale to 0..1 / "
                  "d = mean/std computed from your train images / c = type your own. Choose:",
                  {"i", "h", "n", "d", "c"})
    if n == "c":
        while True:
            mean = parse_floats(ask_human(f"Mean per channel ({k} number(s), 0-1 scale, e.g. 0.485,0.456,0.406):"), k)
            std = parse_floats(ask_human(f"Std per channel ({k} number(s)):"), k)
            if mean and std and min(std) > 0:
                break
            print(f"   give exactly {k} number(s) each; the std must be positive")
        stats = (mean, std)
    else:
        stats = {"i": "imagenet", "h": "half", "n": "raw", "d": "dataset"}[n]
    fill = (0, 0, 0)
    if mode == "pad":
        fill = {"b": (0, 0, 0), "w": (255, 255, 255), "g": (114, 114, 114)}[
            ask_human("Padding colour? b = black / w = white / g = gray. Enter = b:", {"b", "w", "g", ""}) or "b"]
    interp = {"l": "bilinear", "c": "bicubic", "a": "lanczos"}[
        ask_human("Interpolation? l = bilinear / c = bicubic / a = lanczos. Enter = l:", {"l", "c", "a", ""}) or "l"]
    return make_spec("custom", size, mode, resize, interp, stats, color, fill)


# ---------- reading, reshaping, normalising ----------
def load_image(path, color):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with Image.open(path) as im:
            im.load()
            im = ImageOps.exif_transpose(im)
            if im.mode in ("I", "F") or im.mode.startswith("I;"):             # 16-bit etc.: scaled per image
                a = np.asarray(im, dtype=np.float64)
                lo, hi = a.min(), a.max()
                im = Image.fromarray(((a - lo) / (hi - lo) * 255 if hi > lo else np.zeros_like(a)).astype(np.uint8))
            elif im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
                im = im.convert("RGBA")                                          # transparency -> white background
                im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
            return im.convert("RGB" if color == "RGB" else "L")


def apply_geometry(img, spec, resample=None, fill=None):
    """Returns the new image and (scale_x, scale_y, offset_x, offset_y): new_xy = old_xy * scale + offset."""
    W, H = spec["size"]
    w, h = img.size
    rs = resample if resample is not None else INTERP[spec["interp"]]
    fill = spec["fill"] if fill is None else fill
    if spec["mode"] == "stretch":
        return img.resize((W, H), rs), (W / w, H / h, 0.0, 0.0)
    if spec["mode"] == "pad":
        s = min(W / w, H / h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        canvas = Image.new(img.mode, (W, H), fill if img.mode == "RGB" else fill[0])
        ox, oy = (W - nw) // 2, (H - nh) // 2
        canvas.paste(img.resize((nw, nh), rs), (ox, oy))
        return canvas, (nw / w, nh / h, float(ox), float(oy))
    R_ = spec["resize"] or min(W, H)                                              # crop
    s = max(R_ / min(w, h), W / w, H / h)
    nw, nh = max(W, round(w * s)), max(H, round(h * s))
    left, top = (nw - W) // 2, (nh - H) // 2
    return img.resize((nw, nh), rs).crop((left, top, left + W, top + H)), (nw / w, nh / h, float(-left), float(-top))


def to_tensor(img, spec):
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = a[..., None] if a.ndim == 2 else a
    a = (a - np.array(spec["mean"], np.float32)) / np.array(spec["std"], np.float32)
    return a.transpose(2, 0, 1)


def fit_stats(paths, spec, seed=0):
    """Per-channel mean/std over the pixels of (up to STATS_MAX) train images, after the same reshaping."""
    rng = np.random.default_rng(seed)
    s1, s2, cnt = 0.0, 0.0, 0
    for i in rng.choice(len(paths), min(STATS_MAX, len(paths)), replace=False):
        out, _ = apply_geometry(load_image(paths[i], spec["color"]), spec)
        a = np.asarray(out, np.float64) / 255.0
        a = a[..., None] if a.ndim == 2 else a
        s1, s2, cnt = s1 + a.sum(axis=(0, 1)), s2 + (a ** 2).sum(axis=(0, 1)), cnt + a.shape[0] * a.shape[1]
    mean = s1 / cnt
    return mean.tolist(), np.sqrt(np.maximum(s2 / cnt - mean ** 2, 1e-12)).tolist()


# ---------- boxes and masks follow the image (pad / stretch only) ----------
def map_yolo(txt, rec, size0, size1):
    (sx, sy, ox, oy), (w0, h0), (W, H) = rec, size0, size1
    lines = []
    for line in Path(txt).read_text().splitlines():
        t = line.split()
        if len(t) != 5:
            continue
        c, cx, cy, bw, bh = int(float(t[0])), *map(float, t[1:])
        x1, x2 = (cx - bw / 2) * w0 * sx + ox, (cx + bw / 2) * w0 * sx + ox
        y1, y2 = (cy - bh / 2) * h0 * sy + oy, (cy + bh / 2) * h0 * sy + oy
        lines.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def transform_annotation(ref, task, rec, spec, size0, base):
    p = Path(ref)
    if not p.exists():
        return ""
    base.parent.mkdir(parents=True, exist_ok=True)
    if task == "detection" and p.suffix.lower() == ".txt":
        dst = base.with_suffix(".txt")
        dst.write_text(map_yolo(p, rec, size0, spec["size"]))
        return str(dst)
    if task == "segmentation" and p.suffix.lower() == ".png":
        m = Image.open(p)
        if m.mode == "P":
            m = Image.fromarray(np.asarray(m))                                    # keep the class indices
        if m.mode != "L" or m.size != size0:
            return ""
        out, _ = apply_geometry(m, spec, resample=NEAREST, fill=(0, 0, 0))
        dst = base.with_suffix(".png")
        out.save(dst)
        return str(dst)
    return ""


def run_set(work, spec, set_dir, task, workers, want_tensors):
    def one(i):
        row = work.loc[i]
        try:
            img = load_image(row["clean_path"], spec["color"])
            out, rec = apply_geometry(img, spec)
            dst = set_dir / row["split"] / Path(row["rel"]).with_suffix(".png")
            dst.parent.mkdir(parents=True, exist_ok=True)
            out.save(dst)
            ann, ref = "", row.get("ann_ref")
            if task in ("detection", "segmentation") and isinstance(ref, str) and ref:
                ann = transform_annotation(ref, task, rec, spec, img.size,
                                           set_dir / row["split"] / "labels" / Path(row["rel"]))
            return i, str(dst), ann, (to_tensor(out, spec) if want_tensors else None), ""
        except Exception as e:
            return i, "", "", None, f"{type(e).__name__}: {str(e)[:60]}"
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        return list(tqdm(ex.map(one, work.index), total=len(work), desc=set_dir.name))


def show_samples(work, col, fname, show):
    ok = work[work[col].notna() & (work[col] != "")]
    ok = ok.sample(min(6, len(ok)), random_state=0)
    if ok.empty:
        return
    fig, axes = plt.subplots(2, len(ok), figsize=(2.4 * len(ok), 5.2), squeeze=False)
    for j, (_, r) in enumerate(ok.iterrows()):
        for k, p in enumerate((r["clean_path"], r[col])):
            with Image.open(p) as im:
                im = im.convert("RGB") if im.mode not in ("L", "RGB") else im.copy()
            axes[k, j].imshow(im, cmap="gray" if im.mode == "L" else None)
            axes[k, j].set_title(("original " if k == 0 else "processed ") + f"{im.size[0]}x{im.size[1]}", fontsize=8)
            axes[k, j].axis("off")
    fig.tight_layout()
    fig.savefig(fname, dpi=90)
    if show:
        plt.show()
    plt.close(fig)


# =====================================================================
# THE TOOL
# =====================================================================
@tool
def image_preprocess(config_path: str, workers: int = 8, tensors: bool = False, show: bool = True) -> str:
    """Reshape and normalise the split images for the pretrained model(s) the user names (resnet, vgg,
    efficientnet_b3, ...) or for custom settings. Models with the same preprocessing share one output set.
    Saves resized PNGs per split (boxes and masks follow the image), the mean/std to apply at load time,
    optional normalised float32 arrays, and a manifest with the new paths. `config_path` is from image_split."""
    cfg = json.loads(Path(config_path).read_text())
    df = pd.read_csv(cfg["manifest"], keep_default_na=False, na_values=[""])
    if "split" not in df.columns:
        return "The manifest has no 'split' column: run image_split first."
    task = cfg["task"]
    stem = Path(cfg["manifest"]).stem
    for suf in ("_manifest_split", "_manifest_labeled", "_manifest_quality", "_manifest_clean", "_manifest"):
        stem = stem.replace(suf, "")
    if "clean_path" not in df.columns:
        df["clean_path"] = df["path"]
    work = df[df["split"].isin(SPLITS)].copy()
    train_paths = work.loc[work["split"] == "train", "clean_path"].tolist()
    print(f"\n{len(work)} images to preprocess ({work['split'].value_counts().to_dict()}), task: {task}.")

    # ---- 1. which model(s)? ----
    ans = ask_human("Which pretrained model(s) will you use? Names separated by commas (e.g. resnet50, vgg16, "
                    "efficientnet_b3), the word custom to set your own preprocessing, or both:")
    specs, want_custom = [], False
    for tok in [t.strip() for t in re.split(r"[,;]", ans) if t.strip()]:
        if tok.lower() == "custom":
            want_custom = True
            continue
        key = resolve_model(tok)
        if key is None:
            a = ask_human(f"I do not know '{tok}'. u = use the ImageNet defaults (224, resize 256, ImageNet mean/std) "
                          f"/ s = skip it / c = set it up as custom. Choose:", {"u", "s", "c"})
            if a == "c":
                want_custom = True
                continue
            if a == "s":
                continue
            key = "resnet"
        print(f"   {tok} -> {key}")
        specs.append((tok, model_spec(key)))
    if want_custom:
        specs.append(("custom", custom_spec(task)))
    if not specs:
        return "No model or custom settings given: nothing to do."

    # ---- 2. one output set per distinct preprocessing ----
    sets = {}
    for tok, spec in specs:
        if task in ("detection", "segmentation") and spec["mode"] == "crop":
            print(f"   {tok}: a center-crop would cut boxes/masks, so padding is used instead.")
            spec = {**spec, "mode": "pad"}
        key = json.dumps({k: v for k, v in spec.items() if k != "name"}, sort_keys=True)
        sets.setdefault(key, {"spec": spec, "models": []})["models"].append(tok)
    plan = {}
    for s in sets.values():
        spec = s["spec"]
        if spec["norm"] == "dataset":
            if not train_paths:
                return "There are no train images to compute the mean/std from."
            spec["mean"], spec["std"] = fit_stats(train_paths, spec)
            print(f"   mean/std from {min(STATS_MAX, len(train_paths))} train images: "
                  f"{np.round(spec['mean'], 4).tolist()} / {np.round(spec['std'], 4).tolist()}")
        base = re.sub(r"[^a-z0-9_-]", "", "-".join(dict.fromkeys(m.lower() for m in s["models"])))[:40]
        name = f"{base}_{spec['size'][0]}x{spec['size'][1]}"
        while name in plan:
            name += "_b"
        plan[name] = s

    # ---- 3. process ----
    report = {}
    for name, s in plan.items():
        spec, set_dir = s["spec"], OUT / stem / "preprocessed" / name
        C, (W, H) = len(spec["mean"]), spec["size"]
        use_t = tensors and len(work) * C * H * W * 4 / 1e9 <= MAX_TENSOR_GB
        if tensors and not use_t:
            print(f"   {name}: float arrays would exceed {MAX_TENSOR_GB} GB, skipped (images are still saved).")
        res = run_set(work, spec, set_dir, task, workers, use_t)
        work[f"pre_{name}"] = pd.Series({i: p for i, p, _, _, _ in res})
        if task in ("detection", "segmentation"):
            work[f"pre_ann_{name}"] = pd.Series({i: a for i, _, a, _, _ in res})
        fails = [(work.at[i, "rel"], e) for i, p, _, _, e in res if e]
        if use_t:
            for sp in SPLITS:
                idx = [r for r in res if work.at[r[0], "split"] == sp and r[3] is not None]
                if idx:
                    np.save(set_dir / f"{sp}_x.npy", np.stack([r[3] for r in idx]))
                    (set_dir / f"{sp}_rel.json").write_text(json.dumps([work.at[r[0], "rel"] for r in idx]))
        bad = 0                                                  # quick check of the outputs
        ok = work[work[f"pre_{name}"].notna() & (work[f"pre_{name}"] != "")]
        for p in ok[f"pre_{name}"].sample(min(30, len(ok)), random_state=0):
            with Image.open(p) as im:
                bad += int(im.size != (W, H) or im.mode != ("RGB" if spec["color"] == "RGB" else "L"))
        n_ann = int((work.get(f"pre_ann_{name}", pd.Series(dtype=object)).fillna("") != "").sum())
        show_samples(work, f"pre_{name}", set_dir / "samples.png", show)
        report[name] = {**{k: v for k, v in spec.items() if k != "name"}, "models": s["models"], "dir": str(set_dir),
                        "images": len(ok), "failed": fails[:5], "n_failed": len(fails), "wrong_shape": bad,
                        "annotations_transformed": n_ann, "tensors": bool(use_t)}
        print(f"\n{name}: models {s['models']} | {W}x{H} {spec['mode']} {spec['color']} | normalization {spec['norm']} "
              f"| images {len(ok)} | failed {len(fails)} | wrong shape {bad}")
        print(f"   at load time: Normalize(mean={np.round(spec['mean'], 4).tolist()}, std={np.round(spec['std'], 4).tolist()})")

    # ---- 4. save ----
    for c in [c for c in work.columns if c.startswith("pre_")]:
        df[c] = None
        df.loc[work.index, c] = work[c]
    mp, cp = OUT / f"{stem}_manifest_pre.csv", OUT / f"{stem}_image5_config.json"
    df.to_csv(mp, index=False)
    cfg.update({"manifest": str(mp), "stage": "image5", "preprocess": report})
    cp.write_text(json.dumps(cfg, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return f"{len(report)} output set(s): {list(report)}\nManifest: {mp}\nConfig: {cp}"
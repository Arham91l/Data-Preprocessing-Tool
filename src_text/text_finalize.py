# =====================================================================
# TEXT-3: bad texts -> missing labels -> conflicting labels -> split
# =====================================================================
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
from langchain_core.tools import tool
from src_text.text_config import OUT_TEXT_DIR as OUT, ask_human

SPLITS = ("train", "val", "test")
FENCE_K, MAJORITY, BATCH = 3.0, 0.75, 10
LABEL_COL = {"classification": "label", "multilabel": "label", "pair": "label", "regression": "target",
             "text2text": "target_text", "qa": "answer"}
WHAT = {"classification": "label", "multilabel": "label set", "pair": "label", "regression": "number",
        "text2text": "target text", "qa": "answer"}



def snip(s, n=150):
    return str(s).replace("\n", " / ")[:n]


def norm(s):
    return s.fillna("").astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


# ---------- bad texts ----------
def length_limits(n_words):
    t = np.log1p(n_words[n_words > 0])
    q1, med, q3 = t.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    return max(np.expm1(min(q1 - FENCE_K * iqr, med - 0.5)), 1.0), np.expm1(max(q3 + FENCE_K * iqr, med + 0.5))


def gibberish_reason(s):
    t = s.strip()
    if not t:
        return None
    letters, nonspace = sum(c.isalpha() for c in t), sum(not c.isspace() for c in t)
    if nonspace >= 10 and letters / nonspace < 0.5:
        return "mostly symbols or digits"
    toks = t.lower().split()
    if len(toks) >= 8 and len(set(toks)) / len(toks) < 0.25:
        return "the same words repeated"
    words = re.findall(r"[A-Za-z]{5,}", t)
    if len(words) >= 3:
        bad = sum(1 for w in words if not re.search(r"[aeiouyAEIOUY]", w)
                  or re.search(r"[bcdfghjklmnpqrstvwxzBCDFGHJKLMNPQRSTVWXZ]{6,}", w))
        if bad / len(words) > 0.4:
            return "random-looking words"
    return None


def wrong_language(df, declared):
    if "lang" not in df.columns:
        return pd.Series(False, index=df.index)
    ok = ~df["lang"].isin(["short", "unknown", "empty"]) & ~df["lang"].astype(str).str.endswith("-script")
    conf = pd.to_numeric(df.get("lang_conf"), errors="coerce").fillna(0) >= 0.9
    if declared:
        return ok & conf & ~df["lang"].isin(declared)
    top = df.loc[ok, "lang"].value_counts(normalize=True)
    return (ok & conf & (df["lang"] != top.index[0])) if len(top) and top.iloc[0] >= 0.8 else pd.Series(False, index=df.index)


# ---------- labels ----------
def parse_assign(text, n):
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


def resolve_class(tok, classes):
    t = tok.strip()
    for c in classes:
        if c.lower() == t.lower():
            return c
    if t and ask_human(f"New class: '{t}' is not in {classes}. Add it? (y/n)", {"y", "n"}) == "y":
        classes.append(t)
        return t
    return None


def fill_missing(df, miss, task, labcol, classes):
    idx, done, quit_ = list(df.index[miss]), 0, False
    if task in ("text2text", "qa"):
        for k, i in enumerate(idx, 1):
            print(f"\n   ({k}/{len(idx)}) {snip(df.at[i, 'text'], 300)}")
            v = ask_human(f"Type the {WHAT[task]} for this text (Enter = skip, q = quit):")
            if v.lower() == "q":
                break
            if v:
                df.at[i, labcol], df.at[i, "has_label"] = v, "True"
                done += 1
        return done
    for a0 in range(0, len(idx), BATCH):
        chunk = idx[a0:a0 + BATCH]
        for k, i in enumerate(chunk, 1):
            extra = f" || {snip(df.at[i, 'text_b'], 80)}" if task == "pair" and "text_b" in df.columns else ""
            print(f"   {k}. {snip(df.at[i, 'text'], 160)}{extra}")
        while True:
            listing = ", ".join(classes[:15]) if task != "regression" else "a number"
            txt = ask_human(f"Label texts {a0 + 1}-{a0 + len(chunk)} of {len(idx)}. Known: {listing}. Type "
                            f"'1,2,5=cat; 3-4=dog' (multi-label '1=cat|dog'), Enter = skip this sheet, q = quit:")
            if txt.lower() == "q":
                quit_ = True
                break
            if not txt:
                break
            assign, errs = parse_assign(txt, len(chunk))
            vals = {}
            for k, rhs in assign.items():
                if task == "regression":
                    try:
                        vals[k] = str(float(rhs))
                    except ValueError:
                        errs.append(f"{k}: '{rhs}' is not a number")
                else:
                    parts = rhs.split("|") if task == "multilabel" else [rhs]
                    got = [resolve_class(p, classes) for p in parts]
                    if any(g is None for g in got):
                        errs.append(f"{k}: unknown class in '{rhs}'")
                    else:
                        vals[k] = "|".join(sorted(set(got)))
            if errs:
                for e in errs:
                    print("   " + e)
                print("   nothing was applied: fix the line and try again")
                continue
            for k, v in vals.items():
                df.at[chunk[k - 1], labcol], df.at[chunk[k - 1], "has_label"] = v, "True"
                done += 1
            break
        if quit_:
            break
    return done


def resolve_conflicts(df, labcol):
    groups = []
    ex = df.index[df["dup_flag"].eq("label_conflict")]
    for _, g in df.loc[ex].groupby(norm(df.loc[ex, "text"])):
        if g[labcol].dropna().nunique() > 1:
            groups.append(("exact", list(g.index)))
    for _, g in df[df["dup_cluster"].notna()].groupby("dup_cluster"):
        if g[labcol].dropna().nunique() > 1:
            groups.append(("near", list(g.index)))
    if not groups:
        return []
    n_ex = sum(1 for k, _ in groups if k == "exact")
    pol = ask_human(f"Conflicts: {n_ex} exact-text and {len(groups) - n_ex} near-duplicate group(s) have different "
                    f"labels. a = ask me about each / m = take the clear majority automatically (3+ copies, "
                    f">= {MAJORITY:.0%}) and ask about the rest / k = keep all as they are. Choose:", {"a", "m", "k"})
    drop = []
    for n_i, (kind, idx) in enumerate(groups, 1):
        if pol == "k":
            break
        vc = df.loc[idx, labcol].dropna().value_counts()
        opts = sorted(vc.index, key=lambda o: (-vc[o], min(i for i in idx if df.at[i, labcol] == o)))
        pick = None
        if pol == "m" and len(idx) >= 3 and vc.max() / vc.sum() >= MAJORITY:
            pick = opts[0]
        else:
            for i in idx[:3]:
                print(f"   [{df.at[i, labcol]}] {snip(df.at[i, 'text'], 110)}")
            listing = " | ".join(f"#{k + 1} = {o[:30]!r} ({vc[o]}x)" for k, o in enumerate(opts))
            a = ask_human(f"Conflict ({n_i}/{len(groups)}, {kind}): {listing}. Type #number to give the whole group "
                          f"that label, another label, d = drop all, k = keep as they are, q = stop asking. Choose:").strip()
            m = re.fullmatch(r"#(\d+)", a)
            if a.lower() == "q":
                break
            if a.lower() in ("k", ""):
                continue
            if a.lower() == "d":
                drop += idx
                continue
            pick = opts[int(m.group(1)) - 1] if m and 1 <= int(m.group(1)) <= len(opts) else a
        df.loc[idx, labcol] = pick
        df.loc[idx, "has_label"] = "True"
        df.loc[idx, "dup_flag"] = np.nan
        if kind == "exact":
            drop += idx[1:]
    return drop


# ---------- split ----------
def parse_split(text, default):
    t = text.strip()
    if not t:
        return default, None
    try:
        nums = [float(x) for x in re.split(r"[\s/,;:]+", t) if x]
    except ValueError:
        return None, "use numbers like 70/15/15"
    if len(nums) == 2:
        nums = [nums[0], 0.0, nums[1]]
    if len(nums) != 3:
        return None, "give train/val/test (three numbers) or train/test (two)"
    if all(0 <= x <= 1 for x in nums) and abs(sum(nums) - 1) < 1e-6:
        nums = [x * 100 for x in nums]
    if min(nums) < 0 or abs(sum(nums) - 100) > 0.01:
        return None, f"the shares must add up to 100 (they add up to {sum(nums):g})"
    if nums[0] <= 0 or nums[1] + nums[2] <= 0:
        return None, "train needs a share and so does validation or test"
    return tuple(nums), None


def class_matrix(df, task, labcol):
    if task == "regression":
        M = pd.get_dummies(pd.qcut(pd.to_numeric(df["target"], errors="coerce"), 5, duplicates="drop").astype(str)).astype(float)
    elif labcol == "label":
        M = df["label"].where(df["label"].notna(), "(none)").astype(str).str.get_dummies(sep="|").astype(float)
    else:
        M = pd.DataFrame(index=df.index)
    M["__n"] = 1.0
    return M


def assign_groups(V, ratios, seed):
    rng = np.random.default_rng(seed)
    X = V.values.astype(float)
    tot = X.sum(axis=0)
    T = np.outer(ratios, tot)
    den, cur = np.maximum(T, 1.0), np.zeros_like(T)
    order = np.lexsort((rng.random(len(X)), -(X / np.maximum(tot, 1.0)).sum(axis=1)))
    out = np.full(len(X), -1)
    for g in order:
        costs = [(((cur[s] + X[g] - T[s]) / den[s]) ** 2).sum() - (((cur[s] - T[s]) / den[s]) ** 2).sum()
                 if ratios[s] > 0 else np.inf for s in range(3)]
        s = int(np.argmin(costs))
        out[g], cur[s] = s, cur[s] + X[g]
    return pd.Series(out, index=V.index)


def assign_time(work, ratios):
    key = pd.to_numeric(work["order"], errors="coerce")
    if key.notna().mean() < 0.9:
        key = pd.to_datetime(work["order"], errors="coerce").map(lambda t: t.value if pd.notna(t) else np.nan)
    unit = work.assign(_k=key).groupby("split_group")["_k"].min().sort_values(kind="stable", na_position="last")
    sizes = work.groupby("split_group").size().reindex(unit.index)
    frac = sizes / sizes.sum()
    start = frac.cumsum() - frac
    return pd.Series(np.where(start < ratios[0] - 1e-9, 0, np.where(start < ratios[0] + ratios[1] - 1e-9, 1, 2)),
                     index=unit.index)


def crossing(df):
    d = df[df["split"].isin(SPLITS)]
    n = d.groupby("split_group")["split"].nunique()
    return n[n > 1].index.tolist()


# =====================================================================
# THE TOOL
# =====================================================================
@tool
def text_finalize(config_path: str, seed: int = 42) -> str:
    """Fix bad texts (too short/long, gibberish, wrong language), handle missing labels (fill in, drop, keep),
    resolve conflicting labels, then split: an existing split is kept, otherwise the human gives the percentages and
    a group-aware, class-balanced (or chronological) split is made. `config_path` is from text_dedup."""
    cfg = json.loads(Path(config_path).read_text())
    df = pd.read_csv(cfg["manifest"], dtype=str, keep_default_na=False, na_values=[""])
    task = cfg["task"]
    labcol = LABEL_COL.get(task)
    stem = Path(cfg["manifest"]).stem
    for suf in ("_manifest_dedup", "_manifest_clean", "_manifest"):
        stem = stem.replace(suf, "")
    for c in ("dup_flag", "dup_cluster", "quality_flags"):
        if c not in df.columns:
            df[c] = np.nan
    df["split_group"] = df["split_group"].fillna(df["doc_id"]) if "split_group" in df.columns else df["doc_id"]
    n0, classes = len(df), list(cfg.get("classes") or [])

    # ---- A. bad texts ----
    df["n_words"] = df["text"].fillna("").str.split().str.len()
    lo, hi = length_limits(df["n_words"])
    issues = {"too short": df["n_words"] < lo, "too long": df["n_words"] > hi,
              "gibberish": df["text"].fillna("").map(gibberish_reason).notna(),
              "wrong language": wrong_language(df, [x.lower() for x in cfg.get("languages") or []])}
    drop, flags = pd.Series(False, index=df.index), pd.Series("", index=df.index)
    print(f"\nTEXT QUALITY (limits from your data: {lo:.0f} to {hi:.0f} words)")
    for name, mask in issues.items():
        mask = mask & ~drop
        if not mask.any():
            continue
        for i in df.index[mask][:3]:
            why = gibberish_reason(str(df.at[i, "text"])) if name == "gibberish" else ""
            print(f"   [{name}] ({df.at[i, 'n_words']:.0f} words) {snip(df.at[i, 'text'], 100)!r} {why or ''}")
        can_cut = name == "too long" and task not in ("qa", "ner")
        a = ask_human(f"Bad texts: {int(mask.sum())} text(s) are {name}. d = drop them / k = keep them, marked in "
                      f"'quality_flags'" + (" / t = truncate them to the limit" if can_cut else "") + ". Choose:",
                      {"d", "k"} | ({"t"} if can_cut else set()))
        flags[mask] += name + ";"
        if a == "d":
            drop |= mask
        elif a == "t":
            for i in df.index[mask]:
                df.at[i, "text"] = " ".join(str(df.at[i, "text"]).split()[:int(hi)])
    if drop.any() and labcol == "label":
        before = df["label"].dropna().str.split("|").explode().value_counts()
        after = df.loc[~drop, "label"].dropna().str.split("|").explode().value_counts().reindex(before.index).fillna(0)
        hit = {c: f"{b}->{int(after[c])}" for c, b in before.items() if after[c] < 0.7 * b or after[c] < 10 <= b}
        if hit and ask_human(f"Uneven loss: these classes would shrink a lot: {hit}. Continue with the removal? (y/n)",
                             {"y", "n"}) == "n":
            drop[:] = False
    df["quality_flags"] = flags.replace("", np.nan)
    n_bad = int(drop.sum())
    df = df[~drop].reset_index(drop=True)
    print(f"Bad texts dropped: {n_bad}")

    # ---- B. missing labels ----
    n_filled = 0
    if labcol and task not in ("ner", "unlabeled"):
        hl = df["has_label"].astype(str).str.lower().eq("true")
        miss = (df[labcol].isna() | (df[labcol].astype(str).str.strip() == "")) & ~hl
        if miss.any():
            opts = {"f", "d", "k", "s"}
            a = ask_human(f"Missing labels: {int(miss.sum())} of {len(df)} texts have no {WHAT[task]}. f = fill them in "
                          f"now / d = drop them / k = keep them unlabeled (left out of the split) / s = stop. Choose:", opts)
            if a == "s":
                return "Stopped: nothing was saved."
            if a == "f":
                n_filled = fill_missing(df, miss, task, labcol, classes)
            elif a == "d":
                df = df[~miss].reset_index(drop=True)

    # ---- C. conflicting labels ----
    drop_idx = resolve_conflicts(df, labcol) if labcol in ("label", "target", "target_text", "answer") else []
    if drop_idx:
        df = df.drop(index=drop_idx).reset_index(drop=True)
        print(f"Conflicting texts dropped: {len(drop_idx)}")

    # ---- D. split ----
    hl = df["has_label"].astype(str).str.lower().eq("true") if task not in ("ner", "unlabeled") else pd.Series(True, index=df.index)
    work = df[hl]
    shares, source = None, "computed"
    if "split_hint" in df.columns and df["split_hint"].notna().sum() and df["split_hint"].nunique() >= 2:
        df["split"] = df["split_hint"].where(hl)
        source = "existing"
        print(f"\nThe data already has a split: {df['split'].value_counts().to_dict()}. No new split is needed.")
        cross = crossing(df)
        if cross:
            a = ask_human(f"Leakage across the existing split: {len(cross)} group(s) of near-duplicates or your own groups "
                          f"appear in more than one split. k = keep as is / m = move them to the split holding most of "
                          f"each group / r = re-split everything. Choose:", {"k", "m", "r"})
            if a == "m":
                for g in cross:
                    rows = df[(df["split_group"] == g) & df["split"].isin(SPLITS)]
                    vc = rows["split"].value_counts()
                    df.loc[rows.index, "split"] = max(vc.index, key=lambda s: (vc[s], s == "train"))
            elif a == "r":
                source = "computed"
    if source == "computed":
        default = (100 - float(cfg.get("val_pct", 15)) - float(cfg.get("test_pct", 15)),
                   float(cfg.get("val_pct", 15)), float(cfg.get("test_pct", 15)))
        while True:
            shares, err = parse_split(ask_human(f"Split shares as train/val/test in percent (e.g. 70/15/15; val or test "
                                                f"may be 0). Enter = {default[0]:g}/{default[1]:g}/{default[2]:g}:"), default)
            if not err:
                break
            print("   " + err)
        ratios = [x / 100 for x in shares]
        if cfg.get("time_ordered") and "order" in work.columns:
            a = assign_time(work, ratios)
            print("   rows are ordered in time: chronological split (no class balancing).")
        else:
            a = assign_groups(class_matrix(work, task, labcol).groupby(work["split_group"]).sum(), ratios, seed)
        df["split"] = None
        df.loc[work.index, "split"] = work["split_group"].map(a).map(dict(enumerate(SPLITS)))
    df.loc[~hl, "split"] = "unlabeled"

    tab = df["split"].value_counts().reindex(list(SPLITS) + ["unlabeled"]).fillna(0).astype(int)
    print("\nSPLIT:", tab.to_dict(), f"| leakage groups: {len(crossing(df))}")
    if labcol == "label":
        d = df[df["split"].isin(SPLITS)]
        e = d.assign(_l=d["label"].fillna("(none)").str.split("|")).explode("_l")
        ct = pd.crosstab(e["_l"], e["split"]).reindex(columns=list(SPLITS), fill_value=0)
        print(ct.to_string())
        share = ct.div(ct.sum(axis=0).replace(0, np.nan), axis=1)
        dev = (share.sub(ct.sum(axis=1) / ct.values.sum(), axis=0).abs().max(axis=1) * 100)
        if (dev > 5).any():
            print(f"   WARNING: class share differs by more than 5 points: {dev[dev > 5].round(1).to_dict()}")
    for s in ("val", "test"):
        if 0 < tab[s] < 20:
            print(f"   WARNING: {s} has only {tab[s]} texts")

    # ---- save ----
    df["split_source"] = source
    mp, cp = OUT / f"{stem}_manifest_final.csv", OUT / f"{stem}_text3_config.json"
    df.to_csv(mp, index=False)
    labeled_now = int(df["has_label"].astype(str).str.lower().eq("true").sum()) if "has_label" in df.columns else len(df)
    cfg.update({"manifest": str(mp), "stage": "text3", "classes": sorted(classes), "texts": len(df), "labeled": labeled_now,
                "split_counts": tab.to_dict(), "split_source": source,
                "removed": {"bad_texts": n_bad, "conflicts": len(drop_idx)}, "labels_filled": n_filled})
    cp.write_text(json.dumps(cfg, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return (f"{n0} -> {len(df)} texts; bad texts dropped {n_bad}, labels filled {n_filled}; split ({source}): "
            f"{tab.to_dict()}\nManifest: {mp}\nConfig: {cp}")
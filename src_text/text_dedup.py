# =====================================================================
# TEXT-2: samples, vocabulary, language, exact duplicates, near-duplicates, conflicting labels
# Optional: pip install langdetect
# =====================================================================
import re
import json
import string
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from langchain_core.tools import tool
from src_text.text_config import OUT_TEXT_DIR as OUT, ask_human

try:
    from langdetect import detect_langs, DetectorFactory
    DetectorFactory.seed = 0
except ImportError:
    detect_langs = None

NEAR = 0.8                  # word 3-gram Jaccard similarity that counts as a near-duplicate
MIN_WORDS = 5               # shorter texts are not compared for near-duplicates
MAJORITY = 0.75
LANG_MAX = 20000            # language is detected on at most this many texts
PUNCT = string.punctuation + "“”‘’…।॥—–«»"
LABEL_COL = {"classification": "label", "multilabel": "label", "pair": "label", "regression": "target",
             "text2text": "target_text", "qa": "answer"}
SCRIPTS = {"latin": "A-Za-z\u00c0-\u024f", "devanagari": "\u0900-\u097f", "arabic": "\u0600-\u06ff",
           "cyrillic": "\u0400-\u04ff", "cjk": "\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af", "bengali": "\u0980-\u09ff",
           "tamil": "\u0b80-\u0bff", "telugu": "\u0c00-\u0c7f", "gujarati": "\u0a80-\u0aff"}



def snip(s, n=150):
    return str(s).replace("\n", " ⏎ ")[:n]


def norm(s):
    return s.fillna("").astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def make_key(df, task):
    if task == "pair":
        return norm(df["text"]) + " || " + norm(df["text_b"])
    if task == "qa":
        return norm(df["context"]) + " || " + norm(df["question"])
    return norm(df["text"])


# ---------- 1. what the data looks like ----------
def show_samples(df, labcol):
    rng = np.random.default_rng(0)
    tag = lambda i: f"[{str(df.at[i, labcol])[:30]}] " if labcol and pd.notna(df.at[i, labcol]) else ""
    print("\nSAMPLE TEXTS")
    for i in rng.choice(df.index, min(5, len(df)), replace=False):
        print(f"   {tag(i)}{snip(df.at[i, 'text'])}")
    if labcol == "label" and df["label"].notna().any():
        print("   -- per class --")
        for lab in df["label"].value_counts().index[:5]:
            g = df[df["label"] == lab]
            for i in g.sample(min(2, len(g)), random_state=0).index:
                print(f"   {tag(i)}{snip(df.at[i, 'text'], 110)}")
    ne = df[df["n_chars"] > 0].sort_values("n_chars")
    print("   -- shortest / longest --")
    for i in list(ne.index[:2]) + list(ne.index[-2:]):
        print(f"   ({df.at[i, 'n_chars']} chars) {snip(df.at[i, 'text'], 110)}")


def tokens(s):
    return [w for w in (x.strip(PUNCT) for x in s.lower().split()) if w]


def vocab_report(texts):
    c, dfc, n_tok = Counter(), Counter(), 0
    for s in texts:
        t = tokens(s)
        n_tok += len(t)
        c.update(t)
        dfc.update(set(t))
    V = len(c)
    cum = np.cumsum(sorted(c.values(), reverse=True)) / max(n_tok, 1)
    rep = {"texts": len(texts), "tokens": n_tok, "vocabulary": V, "vocabulary_in_2plus_texts": sum(v >= 2 for v in dfc.values()),
           "one_off_share": round(sum(v == 1 for v in c.values()) / max(V, 1), 3),
           "words_covering_90pct": int(np.searchsorted(cum, 0.9)) + 1 if n_tok else 0,
           "avg_tokens_per_text": round(n_tok / max(len(texts), 1), 1)}
    return rep, c.most_common(12)


def detect_lang(s):
    if len(s.strip()) < 20:
        return "short", 0.0
    if detect_langs is not None:
        try:
            r = detect_langs(s[:1000])[0]
            return r.lang, round(r.prob, 2)
        except Exception:
            return "unknown", 0.0
    counts = {k: len(re.findall(f"[{v}]", s)) for k, v in SCRIPTS.items()}
    k = max(counts, key=counts.get)
    return (f"{k}-script" if counts[k] else "unknown"), 0.0


def add_language(df, declared):
    idx = df.index if len(df) <= LANG_MAX else df.sample(LANG_MAX, random_state=0).index
    res = df.loc[idx, "text"].map(lambda s: detect_lang(s) if isinstance(s, str) else ("empty", 0.0))
    df["lang"] = res.map(lambda r: r[0])
    df["lang_conf"] = res.map(lambda r: r[1])
    flag = pd.Series(False, index=df.index)
    if declared:
        odd = ~df["lang"].isin(declared + ["short", "unknown", "empty"]) & ~df["lang"].fillna("").str.endswith("-script")
        flag = odd & (df["lang_conf"] >= 0.9)
    df["lang_flag"] = flag
    return df["lang"].value_counts(dropna=True).head(8).to_dict(), int(flag.sum()), len(idx)


# ---------- 2. exact duplicates and conflicting labels ----------
def lab_values(df, idx, labcol, task):
    v = df.loc[idx, labcol]
    return pd.to_numeric(v, errors="coerce").round(6).dropna().unique() if task == "regression" else v.dropna().unique()


def resolve_conflicts(df, conflicts, labcol):
    """-> (indices to drop, log rows). Clear majority first (if allowed), then the human."""
    n = len(conflicts)
    pol = ask_human(f"Conflicts: {n} text(s) appear with different {labcol} values. m = use the clear majority "
                    f"automatically (3+ copies, >= {MAJORITY:.0%} agree) and ask about the rest / a = ask me about each / "
                    f"d = drop all of them / k = keep all as they are. Choose:", {"m", "a", "d", "k"})
    drop, log = [], []
    for n_i, idx in enumerate(conflicts, 1):
        ids = df.loc[idx, "doc_id"].tolist()
        vc = df.loc[idx, labcol].dropna().value_counts()
        first = {o: min(i for i in idx if df.at[i, labcol] == o) for o in vc.index}
        opts = sorted(vc.index, key=lambda o: (-vc[o], first[o]))
        choice, method = None, "human"
        if pol == "k":
            action = "k"
        elif pol == "d":
            action = "d"
        elif pol == "m" and len(idx) >= 3 and vc.max() / vc.sum() >= MAJORITY:
            action, choice, method = "pick", opts[0], "majority"
        else:
            listing = " | ".join(f"#{k + 1} = {o[:40]!r} ({vc[o]} copies)" for k, o in enumerate(opts))
            a = ask_human(f"Same text, different labels ({n_i}/{n}): {snip(df.at[idx[0], 'text'])!r}. Options: {listing}. "
                          f"Type #number, or a different label, d = drop all copies, k = keep all as they are, "
                          f"q = keep all remaining as they are and stop asking. Choose:").strip()
            m = re.fullmatch(r"#(\d+)", a)
            if a.lower() == "q":
                pol, action = "k", "k"
            elif a.lower() in ("k", ""):
                action = "k"
            elif a.lower() == "d":
                action = "d"
            elif m and 1 <= int(m.group(1)) <= len(opts):
                action, choice = "pick", opts[int(m.group(1)) - 1]
            else:
                action, choice = "pick", a
        if action == "k":
            df.loc[idx, "dup_flag"] = "label_conflict"
            log.append({"doc_ids": ids, "options": opts, "method": "kept as they are", "choice": None})
        elif action == "d":
            drop += idx
            log.append({"doc_ids": ids, "options": opts, "method": "dropped all", "choice": None})
        else:
            keep = next((i for i in idx if df.at[i, labcol] == choice), idx[0])
            df.at[keep, labcol] = choice
            df.at[keep, "has_label"] = "True"
            drop += [i for i in idx if i != keep]
            log.append({"doc_ids": ids, "options": opts, "method": method, "choice": choice})
    return drop, log


# ---------- 3. near-duplicates (MinHash + banding, verified with the exact Jaccard) ----------
P = 2147483647


def shingles(text, n=3):
    w = text.split()
    if len(w) < n:
        return {zlib.crc32(" ".join(w).encode())}
    return {zlib.crc32(" ".join(w[i:i + n]).encode()) for i in range(len(w) - n + 1)}


def components(n, links):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in links:
        parent[find(a)] = find(b)
    return [find(i) for i in range(n)]


def near_pairs(sets, thr, perms=64, bands=16, seed=0):
    rng = np.random.default_rng(seed)
    A, B = rng.integers(1, P, perms, dtype=np.int64), rng.integers(0, P, perms, dtype=np.int64)
    rows, buckets, pairs, seen = perms // bands, [dict() for _ in range(bands)], [], set()
    for i, s in enumerate(sets):
        h = np.fromiter(s, dtype=np.int64) % P
        sig = ((A[:, None] * h[None, :] + B[:, None]) % P).min(axis=1)
        for b in range(bands):
            lst = buckets[b].setdefault(sig[b * rows:(b + 1) * rows].tobytes(), [])
            if len(lst) < 200:
                for j in lst:
                    if (j, i) not in seen:
                        seen.add((j, i))
                        if len(sets[j] & s) / len(sets[j] | s) >= thr:
                            pairs.append((j, i))
                lst.append(i)
    return pairs


def near_dup_groups(df, task, thr=NEAR):
    key = make_key(df, task)
    cand = df.index[key.str.split().str.len().fillna(0) >= MIN_WORDS].tolist()
    roots = components(len(cand), near_pairs([shingles(key[i]) for i in cand], thr))
    groups = {}
    for pos, r in enumerate(roots):
        groups.setdefault(r, []).append(cand[pos])
    return [v for v in groups.values() if len(v) > 1]


def make_split_group(df):
    """Near-duplicate clusters and your own groups are merged: the split cell must keep each unit together."""
    parent, first = list(range(len(df))), {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for col in ("dup_cluster", "group"):
        if col not in df.columns:
            continue
        for pos, v in enumerate(df[col]):
            if pd.isna(v) or v == "":
                continue
            if (col, v) in first:
                parent[find(pos)] = find(first[(col, v)])
            else:
                first[(col, v)] = pos
    return [f"g{find(i)}" for i in range(len(df))]


# =====================================================================
# THE TOOL
# =====================================================================
@tool
def text_dedup(config_path: str) -> str:
    """Show sample texts, vocabulary size and language; remove exact duplicates (keep one); resolve the same text
    with different labels (clear majority, else ask the human); tag near-duplicates (ask: tag, drop extras, ignore);
    add a split_group column that keeps near-duplicates and user groups together. `config_path` is from text_clean."""
    cfg = json.loads(Path(config_path).read_text())
    df = pd.read_csv(cfg["manifest"], dtype=str, keep_default_na=False, na_values=[""])
    task = cfg["task"]
    stem = Path(cfg["manifest"]).stem
    for suf in ("_manifest_clean", "_manifest"):
        stem = stem.replace(suf, "")
    n0 = len(df)
    df["n_chars"] = df["text"].fillna("").str.len()
    df["n_words"] = df["text"].fillna("").str.split().str.len()
    labcol = LABEL_COL.get(task) or next((c for c in ("tags", "spans") if c in df.columns), None)
    labcol = labcol if labcol in df.columns else None
    df["dup_flag"], df["dup_cluster"] = np.nan, np.nan

    # ---- 1. look ----
    show_samples(df, labcol)
    rep, top = vocab_report(df["text"].dropna())
    print("\nVOCABULARY")
    print("   " + ", ".join(f"{k}: {v}" for k, v in rep.items()))
    print("   most common: " + ", ".join(f"{w} ({n})" for w, n in top))
    langs, n_odd, n_det = add_language(df, [x.lower() for x in cfg.get("languages") or []])
    print(f"\nLANGUAGE ({'langdetect' if detect_langs else 'writing script only: pip install langdetect'}; "
          f"{n_det} texts checked): {langs}")
    if n_odd:
        print(f"   {n_odd} text(s) look like a language you did not declare ({cfg['languages']}): flagged in 'lang_flag'")

    # ---- 2. exact duplicates and label conflicts ----
    key = make_key(df, task)
    dup = key.duplicated(keep=False) & (norm(df["text"]) != "")
    groups = [list(g) for g in df[dup].groupby(key[dup]).groups.values()]
    drop, log, same, conflict = [], [], 0, []
    for idx in groups:
        if labcol and len(lab_values(df, idx, labcol, task)) > 1:
            conflict.append(idx)
            continue
        keep = next((i for i in idx if labcol and pd.notna(df.at[i, labcol])), idx[0])
        drop += [i for i in idx if i != keep]
        log += [{"dropped": df.at[i, "doc_id"], "kept": df.at[keep, "doc_id"], "reason": "exact duplicate"}
                for i in idx if i != keep]
        same += 1
    print(f"\nEXACT DUPLICATES: {len(drop)} extra copies in {same} group(s) (one copy kept in each)")
    conf_log = []
    if conflict:
        d2, conf_log = resolve_conflicts(df, conflict, labcol)
        drop += d2
        log += [{"dropped": df.at[i, "doc_id"], "reason": "label conflict"} for i in d2]
    df = df.drop(index=drop).reset_index(drop=True)
    print(f"Texts: {n0} -> {len(df)}")

    # ---- 3. near-duplicates ----
    clusters = near_dup_groups(df, task)
    n_near = 0
    if clusters:
        sizes = [len(c) for c in clusters]
        dis = sum(1 for c in clusters if labcol and len(lab_values(df, c, labcol, task)) > 1)
        print(f"\nNEAR-DUPLICATES: {len(clusters)} group(s) covering {sum(sizes)} texts (largest {max(sizes)}; "
              f"{dis} with different labels). Examples:")
        for c in clusters[:3]:
            for i in c[:2]:
                print(f"   [{df.at[i, labcol] if labcol else ''}] {snip(df.at[i, 'text'], 110)}")
            print("   ---")
        a = ask_human(f"Near-duplicates: {len(clusters)} group(s) of nearly identical texts. t = tag them and keep "
                      f"them together in one split later (recommended) / d = drop the extra copies, keep one per group "
                      f"/ k = ignore. Choose:", {"t", "d", "k"})
        if a == "t":
            for k, c in enumerate(clusters):
                df.loc[c, "dup_cluster"] = f"c{k}"
            n_near = sum(sizes)
        elif a == "d":
            drop2 = []
            for c in clusters:
                keep = next((i for i in c if labcol and pd.notna(df.at[i, labcol])), c[0])
                drop2 += [i for i in c if i != keep]
                log += [{"dropped": df.at[i, "doc_id"], "kept": df.at[keep, "doc_id"], "reason": "near duplicate"}
                        for i in c if i != keep]
            df = df.drop(index=drop2).reset_index(drop=True)
            print(f"   dropped {len(drop2)} near-duplicate copies")
    else:
        print("\nNEAR-DUPLICATES: none found")

    # ---- 4. split groups and save ----
    df["split_group"] = make_split_group(df)
    print(f"Split units: {df['split_group'].nunique()} (near-duplicates and your groups merged)")
    mp, cp = OUT / f"{stem}_manifest_dedup.csv", OUT / f"{stem}_text2_config.json"
    df.to_csv(mp, index=False)
    pd.DataFrame(log).to_csv(OUT / f"{stem}_duplicates.csv", index=False)
    pd.DataFrame(conf_log).to_csv(OUT / f"{stem}_conflicts.csv", index=False)
    labeled_now = int(df["has_label"].astype(str).str.lower().eq("true").sum()) if "has_label" in df.columns else len(df)
    cfg.update({"manifest": str(mp), "stage": "text2", "texts": len(df), "labeled": labeled_now, "vocabulary": rep, "languages_found": langs,
                "duplicates": {"exact_dropped": sum(1 for r in log if r["reason"] == "exact duplicate"),
                               "conflict_groups": len(conflict), "near_tagged": n_near,
                               "dropped_total": n0 - len(df)}})
    cp.write_text(json.dumps(cfg, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return (f"{n0} -> {len(df)} texts (exact duplicates dropped {cfg['duplicates']['exact_dropped']}, "
            f"conflict groups {len(conflict)}, near-duplicate texts tagged {n_near})\n"
            f"Manifest: {mp}\nLogs: {OUT / (stem + '_duplicates.csv')}, {OUT / (stem + '_conflicts.csv')}\nConfig: {cp}")
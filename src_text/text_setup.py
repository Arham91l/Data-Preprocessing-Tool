# =====================================================================
# TEXT-0: INTAKE. Load the file, ask the task, which columns are inputs and labels, which texts belong together,
# whether time order matters, the model family and the split wishes. Builds a standard manifest and a first look.
# =====================================================================
import io
import re
import json
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from langchain_core.tools import tool
from src_text.text_config import OUT_TEXT_DIR as OUT, ask_human

SPLIT_COLS = {"split", "set", "subset", "fold", "partition", "phase", "dataset"}
SPLIT_NORM = {"train": "train", "training": "train", "val": "val", "valid": "val", "validation": "val",
              "dev": "val", "test": "test", "testing": "test"}
TASKS = {"c": "classification", "m": "multilabel", "n": "ner", "r": "regression", "q": "qa",
         "s": "text2text", "p": "pair", "u": "unlabeled"}
FAMILIES = {"t": "transformer", "l": "classic", "e": "word_vectors", "r": "rnn_cnn", "p": "llm", "o": "other"}
WHAT = {"classification": "label", "multilabel": "label set", "regression": "target", "qa": "answer",
        "text2text": "target text", "pair": "label"}
MIN_CLASS = 10
HINT = re.compile(r"thread|conversation|dialog|session|author|user|doc|article|story|book|source|site|url|"
                  r"domain|speaker|patient|id$", re.I)
FLAGS = {"garbled characters (mojibake)": r"Ã.|â€|Â\s|\ufffd",
         "HTML tags": r"<\s*/?\s*[a-zA-Z][^>]*>",
         "links": r"https?://|www\.",
         "hidden zero-width characters": "[\u200b\u200c\u200d\u2060\ufeff]",
         "control characters": r"[\x00-\x08\x0b\x0c\x0e-\x1f]"}
SCRIPTS = {"Latin": "A-Za-z\u00c0-\u024f", "Devanagari": "\u0900-\u097f", "Bengali": "\u0980-\u09ff",
           "Gurmukhi": "\u0a00-\u0a7f", "Gujarati": "\u0a80-\u0aff", "Tamil": "\u0b80-\u0bff",
           "Telugu": "\u0c00-\u0c7f", "Arabic": "\u0600-\u06ff\u0750-\u077f", "Cyrillic": "\u0400-\u04ff",
           "Greek": "\u0370-\u03ff", "Hebrew": "\u0590-\u05ff", "Thai": "\u0e00-\u0e7f",
           "CJK": "\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af"}



def _ask_path(prompt):
    while True:
        a = ask_human(prompt)
        p = Path(a.strip('"'))
        if p.exists():
            return str(p)
        print(f"   not found: {a}")


def _ask_column(prompt, cols, default=None, allow_blank=False):
    cols = list(cols)
    while True:
        a = ask_human(prompt + (f" (Enter = '{default}')" if default else ""))
        if a == "":
            if default:
                return default
            if allow_blank:
                return ""
        elif a in cols:
            return a
        print(f"   '{a}' is not a column. Columns: {cols[:25]}")


def _ask_columns(prompt, cols, default=None):
    cols = list(cols)
    while True:
        a = ask_human(prompt + (f" (Enter = '{', '.join(default)}')" if default else ""))
        if a == "" and default:
            return list(default)
        got = [x.strip() for x in a.split(",") if x.strip()]
        if got and all(x in cols for x in got):
            return got
        print(f"   every name must be a column. Columns: {cols[:25]}")


def _ask_int(prompt, default, lo, hi):
    try:
        return int(min(max(float(ask_human(prompt)), lo), hi))
    except ValueError:
        return default


# ---------- loading ----------
def decode_bytes(raw):
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16"), "utf-16"
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8 (with replacements)"


def _cell(v):
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    if pd.isna(v):
        return np.nan
    return v if isinstance(v, str) else str(v)


def _norm_cells(df):
    """Every cell becomes text or NaN. Empty strings are NaN; the text 'NA' or 'None' stays text."""
    df = df.apply(lambda s: s.map(_cell)).astype(object)
    return df.mask(df.eq(""))


def load_input(path):
    p, info = Path(path), {"path": str(path)}
    if p.is_dir():
        rows = []
        for f in sorted(p.rglob("*")):
            if f.is_file() and f.suffix.lower() in (".txt", ".md") and not f.name.startswith("."):
                text, _ = decode_bytes(f.read_bytes())
                rel = f.relative_to(p).as_posix()
                rows.append({"text": text, "file": rel, "folder": rel.rsplit("/", 1)[0] if "/" in rel else ""})
        info.update(format="folder of text files", encoding="mixed")
        return pd.DataFrame(rows), info
    ext = p.suffix.lower()
    if ext in (".xlsx", ".xls"):
        info["format"] = "excel"
        return pd.read_excel(p, dtype=str), info
    if ext == ".parquet":
        info["format"] = "parquet"
        return pd.read_parquet(p), info
    text, enc = decode_bytes(p.read_bytes())
    info["encoding"] = enc
    if ext in (".json", ".jsonl", ".ndjson"):
        info["format"] = "json"
        if ext == ".json":
            obj = json.loads(text)
            if isinstance(obj, dict):
                lists = [v for v in obj.values() if isinstance(v, list)]
                obj = lists[0] if len(lists) == 1 else [obj]
            return pd.json_normalize(obj), info
        return pd.DataFrame([json.loads(l) for l in text.splitlines() if l.strip()]), info
    if ext == ".txt":
        info["format"] = "txt"
        if ask_human("Is each line of the .txt file a separate text? (y/n)", {"y", "n"}) == "y":
            return pd.DataFrame({"text": [l for l in text.splitlines() if l.strip()]}), info
        return pd.DataFrame({"text": [text]}), info
    info["format"] = "csv/tsv"
    return pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str,
                       keep_default_na=False, na_values=[""]), info


# ---------- first look at the columns ----------
def profile_columns(df, n_sample=3000):
    s = df.sample(n_sample, random_state=0) if len(df) > n_sample else df
    rows = []
    for c in df.columns:
        v = s[c].dropna().astype(str)
        filled = int(df[c].notna().sum())
        uniq = int(df[c].nunique(dropna=True))
        ur = uniq / max(filled, 1)
        mean_len = float(v.str.len().mean()) if len(v) else 0.0
        num = float(pd.to_numeric(v, errors="coerce").notna().mean()) if len(v) else 0.0
        date = 0.0
        if len(v) and num < 0.5 and v.str.contains(r"\d").mean() > 0.9:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                date = float(pd.to_datetime(v.head(200), errors="coerce").notna().mean())
        if date >= 0.9:
            kind = "date"
        elif mean_len >= 40 or (mean_len >= 20 and ur > 0.5 and num < 0.5):
            kind = "text"
        elif uniq <= 50 and ur <= 0.5:
            kind = "label"
        elif ur >= 0.98:
            kind = "id"
        elif num >= 0.98:
            kind = "number"
        elif 1 < uniq < 0.8 * max(filled, 1):
            kind = "group?"
        else:
            kind = "other"
        rows.append({"column": c, "filled": filled, "unique": uniq, "mean_len": round(mean_len, 1), "kind": kind,
                     "example": (str(v.iloc[0])[:36] if len(v) else "")})
    return pd.DataFrame(rows)


def suggest_roles(prof):
    by = lambda k: prof[prof["kind"] == k]
    texts = by("text").sort_values("mean_len", ascending=False)["column"].tolist()
    labels = by("label").sort_values("unique")["column"].tolist()
    ids, dates = by("id")["column"].tolist(), by("date")["column"].tolist()
    return {"text": texts[0] if texts else None, "texts": texts, "label": labels[0] if labels else None,
            "id": ids[0] if ids else None, "date": dates[0] if dates else None}


def join_text(df, cols):
    out = df[cols[0]].fillna("").astype(str)
    for c in cols[1:]:
        out = out + "\n" + df[c].fillna("").astype(str)
    return out.str.strip()


# ---------- NER helpers ----------
def check_tags(tag_lists):
    flat = {t for tags in tag_lists for t in tags}
    has_b, has_i = any(t.startswith("B-") for t in flat), any(t.startswith("I-") for t in flat)
    has_e = any(t.startswith(("E-", "S-", "L-", "U-")) for t in flat)
    scheme = "BILOU/BIOES" if has_e else "BIO" if has_b and has_i else "IOB1?" if has_i else "plain labels"
    bad, example = 0, None
    if scheme == "BIO":
        for tags in tag_lists:
            prev = "O"
            for t in tags:
                if t.startswith("I-") and not (prev != "O" and prev[2:] == t[2:]):
                    bad += 1
                    example = example or tags[:10]
                    break
                prev = t
    types = sorted({t[2:] for t in flat if len(t) > 2 and t[1] == "-"})
    return {"scheme": scheme, "invalid_sequences": bad, "example": example, "entity_types": types}


def parse_spans(cell, text):
    """-> (spans, stats). A span is {'start','end','label'}; stats counts format, range and overlap problems."""
    st = {"bad_format": 0, "out_of_range": 0, "overlap": 0}
    if not isinstance(cell, str) or not cell.strip():
        return [], st
    try:
        obj = json.loads(cell)
        spans = []
        for it in obj:
            if isinstance(it, dict):
                s = it.get("start", it.get("start_offset"))
                e = it.get("end", it.get("end_offset"))
                lab = it.get("label", it.get("entity", it.get("type")))
            else:
                s, e, lab = it[0], it[1], it[2]
            spans.append({"start": int(s), "end": int(e), "label": str(lab)})
    except Exception:
        st["bad_format"] = 1
        return [], st
    spans.sort(key=lambda x: (x["start"], x["end"]))
    st["out_of_range"] = sum(1 for x in spans if not 0 <= x["start"] < x["end"] <= len(text))
    st["overlap"] = sum(1 for a, b in zip(spans, spans[1:]) if b["start"] < a["end"])
    return spans, st


def answer_of(cell):
    if not isinstance(cell, str) or not cell.strip():
        return "", None
    c = cell.strip()
    if c.startswith("{"):                                    # SQuAD style {"text": [...], "answer_start": [...]}
        try:
            d = json.loads(c)
            t, s = d.get("text", ""), d.get("answer_start")
            t = t[0] if isinstance(t, list) and t else (t if isinstance(t, str) else "")
            s = s[0] if isinstance(s, list) and s else (s if isinstance(s, int) else None)
            return t, s
        except Exception:
            pass
    return c, None


def _multilabel_values(df):
    form = ask_human("Multi-label format? o = one column per class (0/1) / d = one column holding several labels "
                     "separated by a delimiter. Choose:", {"o", "d"})
    if form == "o":
        while True:
            cols = [c.strip() for c in ask_human("Class columns (comma-separated names):").split(",") if c.strip()]
            if cols and all(c in df.columns for c in cols):
                break
            print(f"   every name must be a column: {list(df.columns)[:20]}")
        pos = df[cols].apply(lambda s: s.astype(str).str.strip().str.lower().isin({"1", "1.0", "true", "yes"}))
        return pos.apply(lambda r: "|".join(c for c in cols if r[c]), axis=1)
    col = _ask_column("Column with the labels (name).", df.columns)
    sep = ask_human("Delimiter between labels (| , ; or the word space). Enter = |:") or "|"
    sep = " " if sep.lower() == "space" else sep
    return df[col].map(lambda s: "|".join(sorted(x.strip() for x in str(s).split(sep) if x.strip()))
                       if isinstance(s, str) else "")


# ---------- one collector per task: returns (base rows, standard columns, info) ----------
def _text_cols(df, sug, word="text"):
    return _ask_columns(f"Column(s) with the {word} (names separated by commas; several are joined).", df.columns,
                        [sug["text"]] if sug["text"] else None)


def collect_classification(df, sug):
    cols = _text_cols(df, sug)
    lab = _ask_column("Label column (name).", df.columns, sug["label"])
    std = pd.DataFrame(index=df.index)
    std["text"] = join_text(df, cols)
    v = df[lab].map(lambda x: x.strip() if isinstance(x, str) else np.nan)
    std["label"] = v.where(v != "", np.nan)
    std["has_label"] = std["label"].notna()
    return df, std, {"text_columns": cols, "label_column": lab}


def collect_multilabel(df, sug):
    cols = _text_cols(df, sug)
    std = pd.DataFrame(index=df.index)
    std["text"] = join_text(df, cols)
    lab = _multilabel_values(df)
    std["label"] = lab.where(lab != "", np.nan)
    std["has_label"] = std["label"].notna()
    return df, std, {"text_columns": cols}


def collect_regression(df, sug):
    cols = _text_cols(df, sug)
    tgt = _ask_column("Target column (a number per text).", df.columns)
    std = pd.DataFrame(index=df.index)
    std["text"] = join_text(df, cols)
    num = pd.to_numeric(df[tgt], errors="coerce")
    std["target"] = num
    std["has_label"] = num.notna()
    return df, std, {"text_columns": cols, "target_column": tgt,
                     "non_numeric_targets": int(df[tgt].notna().sum() - num.notna().sum())}


def collect_pair(df, sug):
    texts = sug["texts"]
    a = _ask_column("Column with the first text.", df.columns, texts[0] if texts else None)
    b = _ask_column("Column with the second text.", df.columns, texts[1] if len(texts) > 1 else None)
    lab = _ask_column("Label column (name).", df.columns, sug["label"])
    std = pd.DataFrame(index=df.index)
    std["text"], std["text_b"] = df[a].fillna("").astype(str), df[b].fillna("").astype(str)
    v = df[lab].map(lambda x: x.strip() if isinstance(x, str) else np.nan)
    std["label"] = v.where(v != "", np.nan)
    std["has_label"] = std["label"].notna()
    return df, std, {"text_columns": [a, b], "label_column": lab}


def collect_text2text(df, sug):
    cols = _text_cols(df, sug, "source text")
    tgt = _ask_column("Column with the target text (the expected output).", df.columns,
                      next((c for c in sug["texts"] if c not in cols), None))
    std = pd.DataFrame(index=df.index)
    std["text"] = join_text(df, cols)
    t = df[tgt].map(lambda x: x if isinstance(x, str) and x.strip() else np.nan)
    std["target_text"] = t
    std["has_label"] = t.notna()
    src = std["text"].str.strip()
    ok = t.notna()
    ratio = (t[ok].str.len() / src[ok].str.len().replace(0, np.nan)).dropna()
    return df, std, {"text_columns": cols, "target_column": tgt,
                     "copy_rate": round(float((t[ok].str.strip() == src[ok]).mean()), 3) if ok.any() else 0.0,
                     "length_ratio_median": round(float(ratio.median()), 3) if len(ratio) else None}


def collect_unlabeled(df, sug):
    cols = _text_cols(df, sug)
    std = pd.DataFrame(index=df.index)
    std["text"] = join_text(df, cols)
    std["has_label"] = True
    return df, std, {"text_columns": cols}


def collect_qa(df, sug):
    texts = sug["texts"]
    ctx = _ask_column("Column with the context (the passage).", df.columns, texts[0] if texts else None)
    q = _ask_column("Column with the question.", df.columns, texts[1] if len(texts) > 1 else None)
    a = _ask_column("Column with the answer text, or answers as JSON (Enter = none).", df.columns, allow_blank=True)
    st = _ask_column("Column with the answer start character (Enter = find the answer inside the context).",
                     df.columns, allow_blank=True)
    answers, starts = [], []
    for cell in (df[a] if a else [np.nan] * len(df)):
        t, s = answer_of(cell)
        answers.append(t)
        starts.append(s)
    if st:
        sv = pd.to_numeric(df[st], errors="coerce")
        starts = [int(x) if pd.notna(x) else s for x, s in zip(sv, starts)]
    ctx_s = df[ctx].fillna("").astype(str).tolist()
    final, mismatch = [], 0
    for c_text, t, s in zip(ctx_s, answers, starts):
        if not t:
            final.append(np.nan)
            continue
        if s is not None and s >= 0 and c_text[s:s + len(t)] == t:
            final.append(s)
            continue
        j = c_text.find(t)
        if j < 0 or s is not None:
            mismatch += 1
        final.append(j if j >= 0 else np.nan)
    std = pd.DataFrame(index=df.index)
    std["text"], std["context"] = df[ctx].fillna("").astype(str), df[ctx].fillna("").astype(str)
    std["question"] = df[q].fillna("").astype(str)
    std["answer"] = pd.Series([t if t else np.nan for t in answers], index=df.index)
    std["answer_start"] = pd.Series(final, index=df.index)
    std["has_label"] = std["answer"].notna()
    return df, std, {"context_column": ctx, "question_column": q, "answer_column": a or None,
                     "answers_not_matching_context": mismatch}


def collect_ner(df, sug):
    fmt = ask_human("NER format? t = one row per word (sentence id, word, tag) / s = a text column plus a column of "
                    "entity spans (character offsets). Choose:", {"t", "s"})
    if fmt == "t":
        sid_c = _ask_column("Sentence (or document) id column (blank ids are filled from the row above).", df.columns, sug["id"])
        tok_c = _ask_column("Token (word) column.", df.columns)
        tag_c = _ask_column("Tag column (e.g. B-PER, I-PER, O).", df.columns)
        doc_c = _ask_column("Document id column, if sentences belong to documents (Enter = none).", df.columns,
                            allow_blank=True)
        sid = df[sid_c].ffill().fillna("s0")
        g = df.assign(_sid=sid).groupby("_sid", sort=False)
        tokens, tags = g[tok_c].apply(list), g[tag_c].apply(lambda s: s.fillna("O").tolist())
        first = pd.Series(df.index, index=df.index).groupby(sid, sort=False).first()
        base = pd.DataFrame({"tokens": tokens, "tags": tags}).reset_index(drop=True)
        std = pd.DataFrame(index=base.index)
        std["text"] = base["tokens"].map(lambda t: " ".join(map(str, t)))
        std["tokens"] = base["tokens"].map(lambda t: json.dumps(t, ensure_ascii=False))
        std["tags"] = base["tags"].map(json.dumps)
        std["has_label"] = True
        std["source_row"] = first.values
        if doc_c:
            std["group"] = df.assign(_sid=sid, _doc=df[doc_c].ffill()).groupby("_sid", sort=False)["_doc"].first().values
        info = {"format": "word rows", "sentences": len(base), "tokens": int(sum(len(t) for t in base["tokens"])),
                "missing_tags_filled_with_O": int(df[tag_c].isna().sum()), **check_tags(base["tags"].tolist())}
        return base, std, info
    tc = _ask_column("Column with the text for the spans.", df.columns, sug["text"])
    spans_guess = next((c for c in df.columns if df[c].dropna().astype(str).str.startswith("[").mean() > 0.9), None)
    sc = _ask_column("Column with the entity spans (JSON list of {start, end, label} or [start, end, label]).",
                     df.columns, spans_guess)
    texts = df[tc].fillna("").astype(str)
    out, tot, types = [], {"bad_format": 0, "out_of_range": 0, "overlap": 0}, {}
    for text, cell in zip(texts, df[sc]):
        sp, st = parse_spans(cell, text)
        for k in tot:
            tot[k] += st[k]
        for x in sp:
            types[x["label"]] = types.get(x["label"], 0) + 1
        out.append(json.dumps(sp, ensure_ascii=False))
    std = pd.DataFrame(index=df.index)
    std["text"], std["spans"], std["has_label"] = texts, out, True
    return df, std, {"format": "spans", "entity_types": types, "span_problems": tot}


COLLECT = {"c": collect_classification, "m": collect_multilabel, "n": collect_ner, "r": collect_regression,
           "q": collect_qa, "s": collect_text2text, "p": collect_pair, "u": collect_unlabeled}


# ---------- groups, order, split column ----------
def group_candidates(base, prof, exclude):
    out = []
    for _, r in prof.iterrows():
        c = r["column"]
        if c not in base.columns or c in exclude or r["kind"] in ("text", "date", "number"):
            continue
        n_unique = base[c].nunique()
        if 1 < n_unique < 0.8 * len(base):
            sizes = base[c].value_counts()
            out.append({"column": c, "groups": int(n_unique), "median_size": float(sizes.median()),
                        "max_share": round(float(sizes.iloc[0] / len(base)), 3), "hint": bool(HINT.search(c))})
    return sorted(out, key=lambda d: (not d["hint"], -d["groups"]))[:5]


def ask_group(base, std, prof, task, exclude):
    sug, info = None, {"mode": "none"}
    if task == "qa":
        h = std["context"].fillna("").map(lambda s: hashlib.md5(s.encode("utf-8")).hexdigest()[:10])
        sizes = h.value_counts()
        if 1 < len(sizes) < 0.8 * len(std):
            sug = h
            print(f"\nQuestions share passages: {len(sizes)} different contexts, about {sizes.median():.0f} questions each.")
    cands = group_candidates(base, prof, exclude)
    if cands:
        print("\nColumns that could define groups:")
        print(pd.DataFrame(cands).drop(columns="hint").to_string(index=False))
    opts = {"n", "t"} | ({"a"} if sug is not None else set())
    mode = ask_human("Do some texts belong together and must stay in the same split (comments of one thread, "
                     "messages of one conversation, sentences of one document, posts of one author, questions "
                     "about the same passage)? n = no / t = a column in the table"
                     + (" / a = use the passage suggestion above" if sug is not None else "") + ". Choose:", opts)
    group = None
    if mode == "a":
        group, info = sug, {"mode": "same passage"}
    elif mode == "t":
        col = _ask_column("Group column (name).", base.columns)
        group, info = base[col].map(lambda x: str(x) if pd.notna(x) else np.nan), {"mode": "column", "column": col}
    if group is not None:
        g = group.fillna("__nogroup__")
        sizes = g.value_counts()
        info.update(n_groups=int(len(sizes)), texts_per_group={"min": int(sizes.min()),
                    "median": float(sizes.median()), "max": int(sizes.max())}, texts_without_group=int(group.isna().sum()))
        if len(sizes) < 10:
            print(f"   WARNING: only {len(sizes)} groups: a clean train/val/test split may be impossible.")
        if sizes.iloc[0] > 0.4 * len(g):
            print(f"   WARNING: one group holds {sizes.iloc[0] / len(g):.0%} of all texts.")
        if "label" in std.columns and std["label"].notna().any():
            lab = std["label"].fillna("__none__")
            if lab.nunique() > 1 and len(sizes) == lab.nunique() and (pd.crosstab(g, lab) > 0).sum(axis=1).max() == 1:
                print("   WARNING: the group is the same as the label. Pick another group or answer n.")
    return group, info


def parse_dates(s):
    def parse(dayfirst):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pd.to_datetime(s, errors="coerce", dayfirst=dayfirst)
    a, b = parse(False), parse(True)
    base_ok = max(s.notna().mean(), 1e-9)
    differ = float(((a != b) & a.notna() & b.notna()).mean())
    if min(a.notna().mean(), b.notna().mean()) >= 0.9 * base_ok and differ > 0.01:
        ans = ask_human("The dates could be day-first or month-first (for example 03/04/2020). d = day first / "
                        "m = month first. Choose:", {"d", "m"})
        return b if ans == "d" else a
    return a if a.notna().sum() >= b.notna().sum() else b


def ask_order(base, std):
    if ask_human("Does the order matter (news over time, chat turns, a series you want to forecast)? (y/n)",
                 {"y", "n"}) != "y":
        return False, {}
    kind = ask_human("How is the order given? d = a date/time column / o = a numeric order column / "
                     "r = the row order is the order. Choose:", {"d", "o", "r"})
    if kind == "r":
        std["order"] = np.arange(len(std), dtype=float)
        return True, {"source": "row order"}
    if kind == "o":
        col = _ask_column("Numeric order column (name).", base.columns)
        v = pd.to_numeric(base[col], errors="coerce")
        std["order"] = v
        return True, {"source": col, "unparsable": int(base[col].notna().sum() - v.notna().sum())}
    col = _ask_column("Date or time column (name).", base.columns)
    dt = parse_dates(base[col])
    bad = int(base[col].notna().sum() - dt.notna().sum())
    if bad:
        print(f"   {bad} value(s) in '{col}' could not be read as dates.")
    std["order"] = dt.dt.strftime("%Y-%m-%d %H:%M:%S")
    return True, {"source": col, "unparsable": bad, "from": str(dt.min()), "to": str(dt.max())}


def detect_split(df):
    for c in df.columns:
        if c.lower() in SPLIT_COLS:
            v = df[c].astype(str).str.strip().str.lower().map(SPLIT_NORM)
            if v.notna().mean() >= 0.95 and v.dropna().nunique() >= 2:
                return c, v
    if "folder" in df.columns:
        v = df["folder"].astype(str).str.split("/").str[0].str.lower().map(SPLIT_NORM)
        if v.notna().mean() >= 0.95 and v.dropna().nunique() >= 2:
            return "folder", v
    return None, None


# ---------- first look ----------
def first_look(text, label=None):
    t = text.fillna("").astype(str)
    L, W = t.str.len(), t.str.split().str.len().fillna(0)
    q = lambda s: [int(x) for x in s.quantile([0, 0.5, 0.95, 1]).tolist()]
    print(f"\nFIRST LOOK ({len(t)} texts)")
    print(f"   characters min/median/p95/max: {q(L)} | words: {q(W)}")
    empty = int((t.str.strip() == "").sum())
    flags = {"empty or blank": empty}
    for name, rx in FLAGS.items():
        flags[name] = int(t.str.contains(rx, regex=True).sum())
    for name, n in flags.items():
        if n:
            ex = ""
            if name != "empty or blank":
                ex = " e.g. " + repr(t[t.str.contains(FLAGS[name], regex=True)].iloc[0][:50])
            print(f"   {name}: {n}{ex}")
    norm = t.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    dup = int(norm[norm != ""].duplicated().sum())
    print(f"   exact duplicate texts (ignoring case and spacing): {dup}")
    conflicts = None
    if label is not None and label.notna().any():
        g = pd.DataFrame({"t": norm, "l": label}).dropna()
        g = g[g["t"] != ""]
        conflicts = int((g.groupby("t")["l"].nunique() > 1).sum())
        print(f"   the same text with different labels: {conflicts}")
    # scripts
    s = t[t.str.strip() != ""]
    if len(s):
        s = s.sample(min(2000, len(s)), random_state=0)
        counts = pd.DataFrame({k: s.str.count(f"[{rg}]") for k, rg in SCRIPTS.items()})
        tot = counts.sum().sum()
        if tot:
            share = (counts.sum() / tot)
            share = share[share > 0.005].sort_values(ascending=False).round(3).to_dict()
            per_doc = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)
            mixed = float(((per_doc > 0.10).sum(axis=1) >= 2).mean())
            print(f"   writing scripts: {share}; texts mixing two scripts: {mixed:.1%}")
            print("   (all-Latin does not mean English: language is checked in a later cell)")
    return {"flags": flags, "duplicates": dup, "label_conflicts": conflicts}


# =====================================================================
# THE TOOL
# =====================================================================
@tool
def text_setup(path: str = "") -> str:
    """Start the text pipeline: load the file, ask the task (classification, multi-label, NER, regression, QA,
    text-to-text, pairs, none), which columns are input and label, which texts belong together, whether time order
    matters, the model family and the split wishes. Builds a standard manifest and prints a first look.
    Cleans nothing."""
    path = path or _ask_path("File with the texts (CSV, TSV, Excel, JSON, JSONL, Parquet, TXT) or a folder of .txt files:")
    df, info = load_input(path)
    if df.empty:
        return f"No texts found in {path}."
    df = _norm_cells(df)
    print(f"\nLoaded {len(df)} rows x {df.shape[1]} columns ({info['format']}, encoding {info.get('encoding', '-')}).")
    prof = profile_columns(df)
    print(prof.to_string(index=False))
    sug = suggest_roles(prof)

    tkey = ask_human("Task? c = classification (one label per text) / m = multi-label / n = NER (word tags or entity "
                     "spans) / r = regression (a number per text) / q = question answering (context + question -> "
                     "answer) / s = text to text (translation, summarization, instruction -> response) / "
                     "p = text pairs (similarity, entailment) / u = no labels. Choose:", set(TASKS))
    task = TASKS[tkey]
    base, std, tinfo = COLLECT[tkey](df, sug)
    base = base.reset_index(drop=True)
    std = std.reset_index(drop=True)
    if "source_row" not in std.columns:
        std["source_row"] = np.arange(len(std))

    idc = ""
    if "id" in prof["kind"].values and sug["id"] in base.columns and task != "ner":
        idc = _ask_column(f"Column with a unique id for each text, e.g. '{sug['id']}' (Enter = use row numbers).",
                          base.columns, allow_blank=True)
    ids = base[idc].astype(str) if idc else None
    if ids is not None and ids.nunique() != len(ids):
        print(f"   '{idc}' is not unique: row numbers are used instead.")
        ids = None
    std["doc_id"] = ids if ids is not None else [f"t{i:06d}" for i in range(len(std))]

    look = first_look(std["text"], std["label"] if "label" in std.columns else None)
    for k, v in tinfo.items():
        if k not in ("text_columns",) and v not in (None, 0, [], {}):
            print(f"   {k}: {v}")

    # ---- unlabeled ----
    warns, n_unl = [], int((~std["has_label"]).sum())
    if task not in ("unlabeled", "ner") and n_unl:
        opts = {"s", "d", "k"} | ({"v"} if task == "multilabel" else set())
        a = ask_human(f"Unlabeled texts: {n_unl} ({n_unl / len(std):.0%}) have no {WHAT[task]}. s = stop and fix the "
                      f"column / d = drop them from the manifest / k = keep them as unlabeled"
                      + (" / v = they really have no label (keep as empty)" if "v" in opts else "") +
                      (" / v = valid: the question cannot be answered from the context" if task == "qa" else "")
                      + ". Choose:", opts | ({"v"} if task == "qa" else set()))
        if a == "s":
            return "Stopped: fix the columns and run text_setup again."
        if a == "d":
            keep = std["has_label"].values
            base, std = base[keep].reset_index(drop=True), std[keep].reset_index(drop=True)
        elif a == "v":
            std["has_label"] = True
        if len(std) == 0:
            return "No texts left after dropping the unlabeled ones."

    # ---- classes ----
    classes = []
    if "label" in std.columns and std["label"].notna().any():
        counts = std["label"].dropna().str.split("|").explode().value_counts()
        classes = sorted(counts.index.tolist())
        print(f"\nClasses ({len(counts)}): {counts.head(12).to_dict()}" + (" ..." if len(counts) > 12 else ""))
        small = counts[counts < MIN_CLASS]
        if len(small):
            print(f"   WARNING: {len(small)} class(es) have fewer than {MIN_CLASS} texts: {small.head(8).to_dict()}")
            warns.append(f"small classes: {small.to_dict()}")
    if "target" in std.columns:
        print(f"\nTarget: {std['target'].describe().round(3).to_dict()}")

    # ---- groups, order ----
    exclude = [tinfo.get("label_column"), tinfo.get("target_column")] + list(tinfo.get("text_columns", []))
    if "group" in std.columns:
        group, ginfo = std["group"], {"mode": "document id", "n_groups": int(std["group"].nunique())}
        print(f"\nSentences are grouped by the document id ({ginfo['n_groups']} documents).")
    else:
        group, ginfo = ask_group(base, std, prof, task, [c for c in exclude if c])
        std["group"] = group
    ordered, oinfo = ask_order(base, std)

    # ---- existing split ----
    hint, split_choice = None, None
    scol, sval = detect_split(base)
    if scol is not None:
        a = ask_human(f"The table already assigns texts to train/val/test (column '{scol}': "
                      f"{sval.value_counts().to_dict()}). k = keep that split / r = re-split later. Choose:", {"k", "r"})
        split_choice = "keep" if a == "k" else "resplit"
        if a == "k":
            std["split_hint"] = sval.values

    # ---- model, language, split wishes, privacy ----
    fam = FAMILIES[ask_human("Model family? t = transformer (BERT, RoBERTa, T5, GPT...) / l = classic ML on word "
                             "counts or TF-IDF (SVM, Naive Bayes, logistic regression) / e = static word vectors "
                             "(word2vec, fastText, GloVe) / r = RNN or CNN from scratch / p = LLM prompting or "
                             "retrieval / o = other. Enter = t:", {"t", "l", "e", "r", "p", "o", ""}) or "t"]
    tok, cased = "", None
    if fam == "transformer":
        tok = ask_human("Tokenizer or model name (e.g. bert-base-uncased, xlm-roberta-base), or Enter to decide later:")
        cased = None if not tok else ("uncased" not in tok.lower())
    langs = [x.strip().lower() for x in ask_human("Language(s) of the texts as codes, e.g. en or en,hi,mr "
                                                  "(Enter = detect later):").split(",") if x.strip()]
    val = _ask_int("Validation share (percent). Enter = 15:", 15, 0, 40)
    test = _ask_int("Test share (percent). Enter = 15:", 15, 0, 40)
    sensitive = ask_human("Do the texts contain personal data (names, emails, phone numbers, ids) or sensitive "
                          "content (medical, legal, private messages)? (y/n)", {"y", "n"}) == "y"
    allow_llm = False
    if not sensitive:
        allow_llm = ask_human("May a cloud LLM see sample texts later? (y/n)", {"y", "n"}) == "y"
    desc = ask_human("One line describing the dataset (what the texts are, what the label means), or Enter:")

    # ---- save ----
    std["n_chars"] = std["text"].str.len()
    std["n_words"] = std["text"].str.split().str.len().fillna(0).astype(int)
    stem = Path(path).stem or "texts"
    mp, cp = OUT / f"{stem}_manifest.csv", OUT / f"{stem}_text_config.json"
    lead = ["doc_id", "text"]
    std = std[lead + [c for c in std.columns if c not in lead]]
    std.to_csv(mp, index=False)
    cfg = {"source": str(path), "file_info": info, "task": task, "task_info": tinfo, "classes": classes,
           "group": ginfo, "time_ordered": ordered, "order": oinfo, "model_family": fam, "tokenizer": tok,
           "cased": cased, "languages": langs, "val_pct": val, "test_pct": test, "existing_split": split_choice,
           "sensitive": sensitive, "allow_external_llm": allow_llm, "mask_pii": sensitive, "domain": desc,
           "texts": len(std), "labeled": int(std["has_label"].sum()), "first_look": look, "warnings": warns,
           "manifest": str(mp)}
    cp.write_text(json.dumps(cfg, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return (f"task={task}, texts={len(std)}, labeled={cfg['labeled']}, classes={len(classes)}, "
            f"groups={ginfo.get('n_groups', 0)}, time_ordered={ordered}, family={fam}, sensitive={sensitive}\n"
            f"Manifest: {mp}\nConfig: {cp}")
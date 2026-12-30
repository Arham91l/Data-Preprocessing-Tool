# =====================================================================
# TEXT-1: re-read the source, list empty / unreadable files, then clean the texts
# Better results with:  pip install ftfy emoji
# =====================================================================
import re
import html
import json
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from langchain_core.tools import tool
from src_text.text_config import OUT_TEXT_DIR as OUT, ask_human

try:
    import ftfy
except ImportError:
    ftfy = None
try:
    import emoji
except ImportError:
    emoji = None

TEXT_COLS = ("text", "text_b", "target_text", "question", "context", "answer")



# ---------- the cleaning steps (each: text -> text) ----------
URL_RX = re.compile(r"(?i)\b(?:https?://|ftp://|www\.)[^\s<>\"']*[^\s<>\"'.,;:!?)\]]")
EMAIL_RX = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
TAG_RX = re.compile(r"</?[a-zA-Z][^>]*>|<!--.*?-->", re.S)
BAD_MOJI = re.compile(r"Ã|â€|Â")
ALWAYS = {ord(c): None for c in "\u200b\u2060\ufeff\u00ad\u200e\u200f\u202a\u202b\u202c\u202d\u202e"
                                 "\u2066\u2067\u2068\u2069\ufe0e\ufe0f"}
JOINERS = {ord("\u200c"): None, ord("\u200d"): None}
INDIC_ARABIC = re.compile("[\u0600-\u06ff\u0750-\u077f\u0900-\u0dff]")        # joiners matter in these scripts
CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
SPACES = re.compile("[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000\t\r\f\v]")
EMOJI_RX = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF]")
EMOTICONS = {":)": "smiling face", ":-)": "smiling face", ":(": "sad face", ":-(": "sad face",
             ":D": "grinning face", ";)": "winking face", ":P": "tongue out", ":/": "unsure face",
             "<3": "heart", ":'(": "crying face"}
EMOTICON_RX = re.compile(r"(?<![\w/])(?:" + "|".join(re.escape(k) for k in sorted(EMOTICONS, key=len, reverse=True))
                         + r")(?!\w)")


def strip_html(s):
    if "<" not in s and "&" not in s:
        return s
    s = re.sub(r"(?is)<(script|style)\b.*?>.*?</\1>", " ", s)
    s = re.sub(r"(?i)<br\s*/?>|</(p|div|li|tr|h[1-6])>", "\n", s)
    return html.unescape(TAG_RX.sub(" ", s))


def mask_links(s):
    return URL_RX.sub("<URL>", s)


def mask_emails(s):
    return EMAIL_RX.sub("<EMAIL>", s)


def fix_garbled(s):
    if ftfy is not None:
        return ftfy.fix_text(s, uncurl_quotes=False)
    if BAD_MOJI.search(s):                                  # simple fallback: undo "UTF-8 read as cp1252/latin-1"
        for enc in ("cp1252", "latin-1"):
            try:
                t = s.encode(enc).decode("utf-8")
                if len(BAD_MOJI.findall(t)) < len(BAD_MOJI.findall(s)):
                    return t
            except (UnicodeEncodeError, UnicodeDecodeError):
                pass
    return s


def emoji_to_words(s):
    s = EMOTICON_RX.sub(lambda m: f" {EMOTICONS[m.group()]} ", s)
    if emoji is not None and hasattr(emoji, "replace_emoji"):
        return emoji.replace_emoji(s, replace=lambda e, d: " " + d["en"].strip(":").replace("_", " ") + " ")

    def one(m):                                              # fallback: the Unicode name of each symbol
        n = unicodedata.name(m.group(), "").lower()
        return " " if not n or n.startswith(("emoji modifier", "variation")) else f" {n} "
    return EMOJI_RX.sub(one, s)


def remove_hidden(s):
    s = s.translate(ALWAYS)
    if not INDIC_ARABIC.search(s):
        s = s.translate(JOINERS)
    return CONTROL.sub("", s)


def fix_spaces(s):
    s = SPACES.sub(" ", s)
    s = re.sub(r" *\n *", "\n", s)
    s = re.sub(r" {2,}", " ", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


STEPS = [("html", strip_html), ("links", mask_links), ("emails", mask_emails), ("garbled", fix_garbled),
         ("emoji", emoji_to_words), ("hidden", remove_hidden), ("damaged", lambda s: s.replace("\ufffd", "")),
         ("spaces", fix_spaces)]


def clean_text(s, steps, cache):
    """-> (cleaned text, names of the steps that changed it). Identical texts are cleaned once."""
    if s in cache:
        return cache[s]
    out, changed = s, []
    for name, fn in steps:
        t = fn(out)
        if t != out:
            changed.append(name)
            out = t
    cache[s] = (out, changed)
    return cache[s]


def emoji_counts(texts):
    c = Counter()
    for s in texts:
        if emoji is not None and hasattr(emoji, "emoji_list"):
            c.update(e["emoji"] for e in emoji.emoji_list(s))
        else:
            c.update(EMOJI_RX.findall(s))
    return c


# ---------- reading the source again ----------
def _decode(raw):
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16"), "utf-16"
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue


def audit_source(cfg):
    """Empty / unreadable files (folder input) and encoding notes."""
    src, problems, notes = Path(cfg["source"]), [], []
    if src.is_dir():
        for f in sorted(src.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in (".txt", ".md"):
                continue
            rel, raw = f.relative_to(src).as_posix(), f.read_bytes()
            if not raw:
                problems.append({"file": rel, "reason": "empty file (0 bytes)"})
            elif b"\x00" in raw and raw[:2] not in (b"\xff\xfe", b"\xfe\xff"):
                problems.append({"file": rel, "reason": "binary content (null bytes)"})
            else:
                text, enc = _decode(raw)
                if not text.strip():
                    problems.append({"file": rel, "reason": "only whitespace"})
                elif enc not in ("utf-8-sig", "utf-16"):
                    notes.append({"file": rel, "note": f"not UTF-8, read as {enc}"})
    else:
        enc = cfg.get("file_info", {}).get("encoding")
        if enc and enc not in ("utf-8-sig", "utf-16"):
            notes.append({"file": str(src), "note": f"not UTF-8, read as {enc}"})
    return problems, notes


# =====================================================================
# THE TOOL
# =====================================================================
@tool
def text_clean(config_path: str) -> str:
    """Re-read the text source and list empty/unreadable files, then clean the manifest texts: HTML, links, emails,
    garbled characters (mojibake), emoji (to words), hidden characters and odd spaces. Keeps the original as
    'text_raw', logs every change, and asks what to do with empty or unreadable texts. NER texts are only checked.
    `config_path` is the config written by text_setup."""
    cfg = json.loads(Path(config_path).read_text())
    df = pd.read_csv(cfg["manifest"], dtype=str, keep_default_na=False, na_values=[""])
    task = cfg["task"]
    stem = Path(cfg["manifest"]).stem.replace("_manifest", "")

    # ---- 1. the source ----
    problems, notes = audit_source(cfg)
    blank = df["text"].isna() | (df["text"].fillna("").str.strip() == "")
    print("\nSOURCE")
    print(f"Empty or unreadable files: {len(problems)}" if problems else "No empty or unreadable files.")
    for p in problems[:15]:
        print(f"   {p['file']}: {p['reason']}")
    if len(problems) > 15:
        print(f"   ... and {len(problems) - 15} more (see the CSV)")
    for n in notes[:5]:
        print(f"   note: {n['file']}: {n['note']}")
    print(f"Empty texts in the manifest: {int(blank.sum())}")

    # ---- 2. which steps ----
    steps, apply = list(STEPS), True
    if task == "ner":
        print("NER: the texts are checked but not changed (tags and spans would shift).")
        apply = False
    else:
        a = ask_human("Cleaning steps: " + ", ".join(n for n, _ in STEPS) + ". a = apply all / e = turn some OFF / "
                      "n = report only (change nothing). Choose:", {"a", "e", "n"})
        if a == "e":
            off = {x.strip().lower() for x in ask_human("Steps to turn OFF (comma-separated names):").split(",")}
            steps = [(n, f) for n, f in STEPS if n not in off]
        elif a == "n":
            apply = False

    # ---- 3. clean ----
    cols, cache, changes, new = [c for c in TEXT_COLS if c in df.columns], {}, {}, df.copy()
    for c in cols:
        res = df[c].map(lambda s: clean_text(s, steps, cache) if isinstance(s, str) else (s, []))
        new[c] = res.map(lambda r: r[0])
        changes[c] = res.map(lambda r: r[1])
    ch = changes["text"]
    per_step = Counter(s for lst in ch for s in lst)
    print(f"\nTEXTS CHANGED: {int((ch.map(len) > 0).sum())} of {len(df)}")
    for name, _ in steps:
        if per_step.get(name):
            print(f"   {name}: {per_step[name]}")
            for i in df.index[ch.map(lambda l, n=name: n in l)][:2]:
                print(f"      {df.at[i, 'text'][:70]!r} -> {new.at[i, 'text'][:70]!r}")
    ec = emoji_counts(df["text"].dropna().head(20000))
    if ec:
        print("   emojis found: " + ", ".join(f"{e} = {emoji_to_words(e).strip()} (x{n})" for e, n in ec.most_common(8)))
    damaged = int(df["text"].fillna("").str.contains("\ufffd").sum())
    if damaged:
        print(f"   texts with the replacement character (information already lost): {damaged}")

    done = ch.map(len) > 0
    pd.DataFrame({"doc_id": df.loc[done, "doc_id"], "steps": ch[done].map(",".join), "before": df.loc[done, "text"],
                  "after": new.loc[done, "text"]}).head(5000).to_csv(OUT / f"{stem}_text_changes.csv", index=False)
    rows = [{"where": "source file", "item": p["file"], "reason": p["reason"]} for p in problems]
    rows += [{"where": "text", "item": i, "reason": "empty before cleaning"} for i in df.loc[blank, "doc_id"]]
    if not apply:
        pd.DataFrame(rows).to_csv(OUT / f"{stem}_text_problems.csv", index=False)
        return f"Report only: nothing was changed.\nProblems: {OUT / (stem + '_text_problems.csv')}"

    # ---- 4. question answering: the answer positions move with the context ----
    if task == "qa" and "answer" in new.columns:
        starts, lost = [], 0
        for c_text, a in zip(new["context"].fillna(""), new["answer"]):
            j = c_text.find(a) if isinstance(a, str) else -1
            lost += int(isinstance(a, str) and j < 0)
            starts.append(str(j) if j >= 0 else np.nan)
        new["answer_start"] = starts
        print(f"   QA: answer positions recomputed; {lost} answer(s) no longer found in the cleaned context")

    # ---- 5. empty or unreadable after cleaning ----
    if "text_raw" not in new.columns:
        new.insert(2, "text_raw", df["text"])
    bad_files = {p["file"] for p in problems}
    unreadable = pd.Series(False, index=new.index)
    for c in ("doc_id", "source_file"):
        if c in new.columns:
            unreadable |= new[c].isin(bad_files)
    empty = new["text"].isna() | (new["text"].fillna("").str.strip() == "")
    flag = pd.Series(np.nan, index=new.index, dtype=object)
    flag[empty] = "empty text"
    flag[unreadable] = "unreadable file"
    new["flag"] = flag
    rows += [{"where": "text", "item": i, "reason": "empty after cleaning"} for i in new.loc[empty & ~blank, "doc_id"]]
    pd.DataFrame(rows).to_csv(OUT / f"{stem}_text_problems.csv", index=False)
    n_bad = int(flag.notna().sum())
    if n_bad:
        a = ask_human(f"Empty or unreadable texts: {n_bad} ({n_bad / len(new):.0%}). d = drop them / k = keep them, "
                      f"marked in the 'flag' column / s = stop. Choose:", {"d", "k", "s"})
        if a == "s":
            return "Stopped: nothing was saved."
        if a == "d":
            new = new[flag.isna().values].reset_index(drop=True)

    # ---- 6. save ----
    mp, cp = OUT / f"{stem}_manifest_clean.csv", OUT / f"{stem}_text1_config.json"
    new.to_csv(mp, index=False)
    labeled_now = int(new["has_label"].astype(str).str.lower().eq("true").sum()) if "has_label" in new.columns else len(new)
    cfg.update({"manifest": str(mp), "stage": "text1", "texts": len(new), "labeled": labeled_now,
                "cleaning": {"steps": [n for n, _ in steps], "changed_per_step": dict(per_step),
                             "empty_or_unreadable": n_bad, "problem_files": len(problems)}})
    cp.write_text(json.dumps(cfg, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return (f"{len(df)} texts -> {len(new)} kept; changed {int(done.sum())}; steps {dict(per_step)}\n"
            f"Manifest: {mp}\nChanges: {OUT / (stem + '_text_changes.csv')}\n"
            f"Problems: {OUT / (stem + '_text_problems.csv')}\nConfig: {cp}")
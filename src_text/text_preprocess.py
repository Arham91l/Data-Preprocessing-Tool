"""
=============================================================================
TEXT-4: PREPROCESSING AS PER MODEL (src_text/text_preprocess.py)
=============================================================================
PURPOSE:
  Prepares the finalized, split text dataset for the specific model family
  and/or pretrained model chosen in TEXT-0 (text_setup):
    - transformer : Tokenization (AutoTokenizer when available, or clean
                    whitespace/subword fallback), truncation/padding to
                    max_length, task-specific formatting (pairs, QA, seq2seq),
                    and label encoding (label2id).
    - classic     : TF-IDF / Count vectorization fitted STRICTLY on train split
                    (no leakage) and applied to val/test -> .npz + vectorizer.pkl.
    - embeddings / rnn : Train-only vocabulary -> padded integer sequences (.npy).
    - llm / other : Clean prompt/completion JSONL per split.
=============================================================================
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from langchain_core.tools import tool

from src_text.text_config import OUT_TEXT_DIR as OUT, ask_human

SPLITS = ("train", "val", "test")

MODEL_MAX_LEN = {
    "bert": 512,
    "roberta": 512,
    "distilbert": 512,
    "xlm-roberta": 512,
    "albert": 512,
    "electra": 512,
    "t5": 512,
    "bart": 1024,
    "gpt2": 1024,
    "llama": 2048,
}


def _default_max_len(tokenizer_name: str, train_words: pd.Series) -> int:
    """Pick a sensible max token length based on pretrained model limit and 95th percentile word count."""
    p95_tokens = int(np.percentile(train_words.fillna(0), 95) * 1.4) if len(train_words) else 128
    p95_tokens = max(32, min(p95_tokens, 512))
    low = (tokenizer_name or "").lower()
    for key, cap in MODEL_MAX_LEN.items():
        if key in low:
            return min(max(64, p95_tokens), cap)
    return p95_tokens


def _build_label_map(train_df: pd.DataFrame, task: str) -> dict[str, int]:
    """Build label2id strictly from the training split."""
    if task == "classification" and "label" in train_df.columns:
        classes = sorted(train_df["label"].dropna().astype(str).unique().tolist())
        return {c: i for i, c in enumerate(classes)}
    if task == "multilabel" and "label" in train_df.columns:
        classes = sorted({
            lbl.strip()
            for cell in train_df["label"].dropna().astype(str)
            for lbl in cell.split("|")
            if lbl.strip()
        })
        return {c: i for i, c in enumerate(classes)}
    return {}


def _format_record(row: pd.Series, task: str, label2id: dict[str, int]) -> dict:
    """Format one row into a model-ready dictionary based on task."""
    rec: dict = {"doc_id": row.get("doc_id", ""), "split": row.get("split", "")}
    if task == "pair":
        rec["text_a"] = str(row.get("text_a", row.get("text", "")))
        rec["text_b"] = str(row.get("text_b", ""))
    elif task == "qa":
        rec["question"] = str(row.get("question", ""))
        rec["context"] = str(row.get("context", row.get("text", "")))
        rec["answer"] = str(row.get("answer", ""))
        rec["answer_start"] = row.get("answer_start", -1)
    elif task == "text2text":
        rec["input_text"] = str(row.get("text", ""))
        rec["target_text"] = str(row.get("target_text", ""))
    else:
        rec["text"] = str(row.get("text", ""))

    if task == "classification" and "label" in row and pd.notna(row["label"]):
        lbl = str(row["label"])
        rec["label"] = lbl
        if lbl in label2id:
            rec["label_id"] = label2id[lbl]
    elif task == "multilabel" and "label" in row and pd.notna(row["label"]):
        lbls = [x.strip() for x in str(row["label"]).split("|") if x.strip()]
        rec["labels"] = lbls
        if label2id:
            vec = [0] * len(label2id)
            for x in lbls:
                if x in label2id:
                    vec[label2id[x]] = 1
            rec["label_ids"] = vec
    elif task == "regression" and "target" in row and pd.notna(row["target"]):
        try:
            rec["target"] = float(row["target"])
        except (TypeError, ValueError):
            pass
    return rec


def _preprocess_transformer(work: pd.DataFrame, cfg: dict, out_dir: Path, label2id: dict[str, int]) -> dict:
    """Prepare tokenized/truncated JSONL splits for a transformer model."""
    task = cfg["task"]
    tok_name = cfg.get("tokenizer") or ask_human(
        "Transformer model/tokenizer name (e.g. bert-base-uncased, roberta-base, t5-small). Enter = bert-base-uncased:"
    ) or "bert-base-uncased"

    train_words = work.loc[work["split"] == "train", "text"].fillna("").str.split().str.len()
    default_len = _default_max_len(tok_name, train_words)
    raw_len = ask_human(f"Max sequence length in tokens (Enter = {default_len}):")
    try:
        max_len = int(raw_len) if raw_len.strip() else default_len
    except ValueError:
        max_len = default_len

    hf_tokenizer = None
    try:
        from transformers import AutoTokenizer
        hf_tokenizer = AutoTokenizer.from_pretrained(tok_name)
        print(f"   Loaded HuggingFace AutoTokenizer: '{tok_name}' (vocab={hf_tokenizer.vocab_size})")
    except Exception as err:
        print(f"   AutoTokenizer unavailable/offline ({err}); exporting formatted JSONL + word-level truncation (max_len={max_len}).")

    split_files = {}
    for sp in SPLITS:
        sub = work[work["split"] == sp]
        if sub.empty:
            continue
        fp = out_dir / f"{sp}.jsonl"
        records = []
        for _, row in sub.iterrows():
            rec = _format_record(row, task, label2id)
            if hf_tokenizer is not None:
                if task == "pair":
                    enc = hf_tokenizer(rec["text_a"], rec["text_b"], truncation=True, max_length=max_len, padding="max_length")
                elif task == "qa":
                    enc = hf_tokenizer(rec["question"], rec["context"], truncation=True, max_length=max_len, padding="max_length")
                else:
                    enc = hf_tokenizer(rec.get("text", rec.get("input_text", "")), truncation=True, max_length=max_len, padding="max_length")
                rec["input_ids"] = enc["input_ids"]
                rec["attention_mask"] = enc["attention_mask"]
            else:
                words = rec.get("text", rec.get("input_text", "")).split()[:max_len]
                rec["text_truncated"] = " ".join(words)
                rec["n_tokens_est"] = len(words)
            records.append(rec)

        fp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
        split_files[sp] = str(fp)

    return {
        "mode": "transformer",
        "model_or_tokenizer": tok_name,
        "hf_tokenizer_loaded": hf_tokenizer is not None,
        "max_length": max_len,
        "files": split_files,
    }


def _preprocess_classic(work: pd.DataFrame, cfg: dict, out_dir: Path, label2id: dict[str, int]) -> dict:
    """Fit TF-IDF or CountVectorizer strictly on train split and transform val/test."""
    method = ask_human("Classic ML vectorizer? t = TF-IDF / c = CountVectorizer (Bag-of-Words). Enter = t:", {"t", "c", ""}) or "t"
    raw_feat = ask_human("Max vocabulary features (Enter = 10000):")
    try:
        max_features = int(raw_feat) if raw_feat.strip() else 10000
    except ValueError:
        max_features = 10000

    lowercase = not bool(cfg.get("cased", False))
    vec_cls = TfidfVectorizer if method == "t" else CountVectorizer
    vectorizer = vec_cls(max_features=max_features, ngram_range=(1, 2), lowercase=lowercase)

    train_sub = work[work["split"] == "train"]
    if train_sub.empty:
        raise ValueError("Cannot fit vectorizer: 'train' split is empty.")

    X_train = vectorizer.fit_transform(train_sub["text"].fillna("").astype(str))
    sparse.save_npz(out_dir / "train_X.npz", X_train)
    split_shapes = {"train": list(X_train.shape)}

    for sp in ("val", "test"):
        sub = work[work["split"] == sp]
        if not sub.empty:
            X_sp = vectorizer.transform(sub["text"].fillna("").astype(str))
            sparse.save_npz(out_dir / f"{sp}_X.npz", X_sp)
            split_shapes[sp] = list(X_sp.shape)

    with open(out_dir / "vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    # Save formatted JSONL labels/targets alongside sparse matrices
    for sp in SPLITS:
        sub = work[work["split"] == sp]
        if not sub.empty:
            recs = [_format_record(r, cfg["task"], label2id) for _, r in sub.iterrows()]
            (out_dir / f"{sp}_meta.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
            )

    return {
        "mode": "tfidf" if method == "t" else "count",
        "vocab_size": len(vectorizer.vocabulary_),
        "ngram_range": [1, 2],
        "lowercase": lowercase,
        "shapes": split_shapes,
        "vectorizer": str(out_dir / "vectorizer.pkl"),
    }


def _preprocess_sequences(work: pd.DataFrame, cfg: dict, out_dir: Path, label2id: dict[str, int]) -> dict:
    """Build integer vocabulary strictly on train split and export padded/truncated numpy sequences."""
    train_sub = work[work["split"] == "train"]
    train_words = train_sub["text"].fillna("").str.split().str.len()
    default_len = _default_max_len("", train_words)
    raw_len = ask_human(f"Max sequence length for RNN/Embeddings (Enter = {default_len}):")
    try:
        max_len = int(raw_len) if raw_len.strip() else default_len
    except ValueError:
        max_len = default_len

    vocab = {"<PAD>": 0, "<UNK>": 1}
    lowercase = not bool(cfg.get("cased", False))
    for text in train_sub["text"].fillna("").astype(str):
        for w in (text.lower() if lowercase else text).split():
            if w not in vocab:
                vocab[w] = len(vocab)

    (out_dir / "vocab.json").write_text(json.dumps(vocab, indent=2), encoding="utf-8")

    def encode_texts(series: pd.Series) -> np.ndarray:
        arr = np.zeros((len(series), max_len), dtype=np.int32)
        for i, text in enumerate(series.fillna("").astype(str)):
            toks = (text.lower() if lowercase else text).split()[:max_len]
            for j, w in enumerate(toks):
                arr[i, j] = vocab.get(w, 1)
        return arr

    split_shapes = {}
    for sp in SPLITS:
        sub = work[work["split"] == sp]
        if not sub.empty:
            seq = encode_texts(sub["text"])
            np.save(out_dir / f"{sp}_seq.npy", seq)
            split_shapes[sp] = list(seq.shape)

    return {
        "mode": cfg.get("model_family", "rnn"),
        "vocab_size": len(vocab),
        "max_length": max_len,
        "shapes": split_shapes,
        "vocab_file": str(out_dir / "vocab.json"),
    }


def _preprocess_jsonl_only(work: pd.DataFrame, cfg: dict, out_dir: Path, label2id: dict[str, int]) -> dict:
    """Export clean prompt/completion JSONL files for LLM prompting or custom pipelines."""
    files = {}
    for sp in SPLITS:
        sub = work[work["split"] == sp]
        if not sub.empty:
            fp = out_dir / f"{sp}.jsonl"
            recs = [_format_record(r, cfg["task"], label2id) for _, r in sub.iterrows()]
            fp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
            files[sp] = str(fp)
    return {"mode": cfg.get("model_family", "llm"), "files": files}


@tool
def text_preprocess(config_path: str) -> str:
    """Preprocess the split text dataset according to the chosen model family (transformer tokenization,
    train-fitted TF-IDF/Count vectorization, RNN integer sequences, or LLM JSONL export)."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    df = pd.read_csv(cfg["manifest"], dtype=str, keep_default_na=False, na_values=[""])
    if "split" not in df.columns:
        return "The manifest has no 'split' column: run text_finalize first."

    task = cfg["task"]
    family = cfg.get("model_family", "transformer")
    stem = Path(cfg["manifest"]).stem
    for suf in ("_manifest_final", "_manifest_dedup", "_manifest_clean", "_manifest"):
        stem = stem.replace(suf, "")

    work = df[df["split"].isin(SPLITS)].copy()
    if work.empty:
        return "No split rows (train/val/test) found to preprocess."

    out_dir = OUT / stem / "preprocessed"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = work[work["split"] == "train"]
    label2id = _build_label_map(train_df, task)
    if label2id:
        (out_dir / "label2id.json").write_text(json.dumps(label2id, indent=2), encoding="utf-8")

    print(f"\nPreprocessing {len(work)} texts for model_family='{family}', task='{task}'...")
    if family == "transformer":
        report = _preprocess_transformer(work, cfg, out_dir, label2id)
    elif family == "classic":
        report = _preprocess_classic(work, cfg, out_dir, label2id)
    elif family in ("embeddings", "rnn"):
        report = _preprocess_sequences(work, cfg, out_dir, label2id)
    else:
        report = _preprocess_jsonl_only(work, cfg, out_dir, label2id)

    mp = OUT / f"{stem}_manifest_pre.csv"
    cp = OUT / f"{stem}_text4_config.json"
    df.to_csv(mp, index=False)
    cfg.update({
        "manifest": str(mp),
        "stage": "text4",
        "preprocess": report,
        "label2id": label2id,
    })
    cp.write_text(json.dumps(cfg, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    return f"Preprocessed ({report['mode']}) into {out_dir}\nManifest: {mp}\nConfig: {cp}"

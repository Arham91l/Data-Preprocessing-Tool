"""
=============================================================================
ANTIGRAVITY DATA AGENT STUDIO (app.py)
=============================================================================
A Gemini-inspired multi-thread Streamlit dashboard for running, monitoring,
and auditing all three AI Data Agent Pipelines:
  - Tabular Pipeline (src/pipeline_graph.py)
  - Image Pipeline   (src_image/image_pipeline_graph.py)
  - Text Pipeline    (src_text/text_pipeline_graph.py)

Features:
  1. Multi-thread conversations persisted to outputs/ui_threads.json.
  2. Live "LLM Thinking / Performing Step" status stream via LangGraph updates.
  3. Autonomous mode OR Interactive Human-in-the-Loop prompts inside the UI.
  4. Inline EDA charts, Image quality sheets, LLM Audit Verdicts & Data Previews.
  5. Follow-up Q&A chat with ChatGroq grounded in the current run's context.

Run with:
  streamlit run app.py
=============================================================================
"""

import io
import os
import re
import sys
import json
import time
import uuid
import queue
import builtins
import threading
from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src_tabular.config import GROQ_LLM, OUT_DIR, EDA_DIR, set_autonomous_mode
from src_tabular.pipeline_graph import build_pipeline_graph
from src_image.image_pipeline_graph import build_image_pipeline_graph
from src_text.text_pipeline_graph import build_text_pipeline_graph

THREADS_FILE = OUT_DIR / "ui_threads.json"
UPLOAD_DIR = OUT_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. FRIENDLY STEP LABELS ("Thinking / Performing ...")
# ---------------------------------------------------------------------------
STEP_LABELS = {
    # Tabular
    "loader": "📂 Loading raw tabular dataset...",
    "duplicates": "🧹 Scanning & removing exact duplicate rows...",
    "fix_dtypes": "🔧 Inferring & fixing data types (currencies, booleans, dates)...",
    "fe_setup": "✂️ Profiling columns, checking target leakage & splitting train/test...",
    "null_handler": "🩹 Diagnosing missingness (MCAR/MAR/Structural) & fitting train imputation...",
    "llm_null_check": "🤖 LLM thinking: Auditing missing-value treatment & Point B plan...",
    "outlier_handler": "📐 Applying domain rules, shape-adaptive fences & Canary Contest...",
    "llm_outlier_check": "🤖 LLM thinking: Auditing outlier caps & anomaly flags...",
    "fe_create": "🧠 LLM thinking: Proposing domain features & running 5-fold CV Judge...",
    "select_features": "🎯 Pruning noise, constant & collinear features...",
    "run_eda": "📊 Performing EDA & generating diagnostic charts...",
    "return_dataset": "✅ Finalizing clean train & test datasets...",
    # Image
    "drop_broken": "🖼️ Decoding images & quarantining broken files...",
    "same_image_diff_label": "🤖 LLM thinking: Resolving same-image different-label conflicts...",
    "duplicate_handler": "🧹 Dropping MD5 duplicates & clustering near-duplicates...",
    "quality_reader": "🔍 Reading image quality metrics & applying manual thresholds...",
    "remove_bad_images": "✂️ Filtering bad images with class-loss protection...",
    "missing_labels": "🏷️ Finding missing labels / masks / boxes...",
    "split": "⚖️ Creating leakage-free train / val / test split...",
    "preprocess": "⚙️ Reshaping & normalising images for target model(s)...",
    # Text
    "loader_and_setup": "📂 Loading text dataset & configuring task / label columns...",
    "verify_loader_setup": "🤖 LLM thinking: Verifying text loader & setup...",
    "cleaning": "🧹 Cleaning HTML, links, emails, mojibake, emojis & spaces...",
    "verify_cleaning": "🤖 LLM thinking: Verifying text cleaning...",
    "samples_dedup_conflicts": "🔍 Inspecting samples, vocab, duplicates & label conflicts...",
    "verify_dedup_conflicts": "🤖 LLM thinking: Verifying deduplication & conflicts...",
    "split_quality_missing": "✂️ Checking short/long/gibberish texts, missing labels & splitting...",
    "verify_split_quality": "🤖 LLM thinking: Verifying text quality & split...",
    "preprocess_per_model": "⚙️ Tokenizing / vectorizing texts as per model...",
    "verify_preprocess": "🤖 LLM thinking: Verifying model-specific preprocessing...",
    "llm_final_audit": "🤖 LLM thinking: Performing final end-to-end audit...",
}

# Plain-English What & Why explanations shown at each step
STEP_EXPLANATIONS = {
    # Tabular
    "loader": ("Reads the raw CSV/TSV file safely with encoding fallback.", "Prevents crashes from BOM/Latin-1 encodings and preserves raw text tokens."),
    "duplicates": ("Counts and removes exact duplicate rows.", "Prevents identical rows from leaking across train and test splits or inflating correlations."),
    "fix_dtypes": ("Detects booleans, formatted numbers, and dates, saving a dtype plan.", "Fixes strings like '$1,500' or 'Y/N' while deferring disguised null tokens ('na')."),
    "fe_setup": ("Splits into Train/Test, profiles column types, and checks target leakage.", "Splitting BEFORE cleaning stops test-set statistics from leaking into training."),
    "null_handler": ("Diagnoses missingness (Structural, Little's MCAR, Mann-Whitney MAR, Target-AUC) and fits imputation on Train.", "Point B Fix: imputation values are learned only on Train and applied deterministically to Test."),
    "llm_null_check": ("ChatGroq audits the missing-value log and remaining nulls.", "Catches risky skipped columns or inconsistent structural fills before modeling."),
    "outlier_handler": ("Applies domain rules, shape-adaptive fences (Z-score vs Tukey IQR), and Canary Contest (IF vs LOF).", "Protects genuine skewed tails while capping or flagging impossible/corrupted values."),
    "llm_outlier_check": ("ChatGroq audits outlier caps against feature min/mean/max.", "Warns if upper caps might truncate legitimate extreme values (e.g., luxury homes)."),
    "fe_create": ("ChatGroq proposes domain features tested by a 5-Fold CV Judge.", "Accepts only features that improve out-of-fold CV score in >= 3/5 folds (prevents overfitting)."),
    "select_features": ("Prunes constant/ID columns, fold-isolated weak MI features (vs 25-shuffle noise floor), and collinear/VIF/NMI duplicates.", "Removes noise and 2-way/3-way redundancy so models generalize better."),
    "run_eda": ("Generates diagnostic charts and flags skewness, imbalance, and collinearity.", "Gives visual and statistical confirmation before finalizing the dataset."),
    "return_dataset": ("Exports final aligned Train and Test CSVs.", "Delivers clean, leakage-free datasets ready for model training."),
    # Image
    "loader_img": ("Scans folder, imports labels/boxes/masks, detects groups & existing splits.", "Builds a unified manifest without altering original images on disk."),
    "drop_broken": ("Decodes every image and quarantines unreadable/corrupted files.", "Prevents training crashes later from 0-byte or malformed images."),
    "same_image_diff_label": ("Finds identical/near-identical images with conflicting labels (rule -> LLM -> human).", "Removes label noise that confuses vision models."),
    "duplicate_handler": ("Drops exact MD5 duplicates, clusters pHash near-duplicates, and fixes EXIF rotation.", "Keeps near-duplicate photos in the same split so train/val/test never leak."),
    "quality_reader": ("Measures brightness, contrast, blur, noise, entropy, and size using USER_QUALITY_THRESHOLDS.", "Quantifies image quality objectively before filtering."),
    "remove_bad_images": ("Removes or flags low-quality images while guarding against uneven class loss.", "Ensures cleaning does not accidentally wipe out a rare class."),
    "missing_labels": ("Finds unlabeled images / missing boxes / masks for human review or exclusion.", "Guarantees every training sample has a valid supervision target."),
    "split": ("Creates group-aware, chronological, or stratified train/val/test splits.", "Audits split_group leakage and class balance across splits."),
    "preprocess": ("Resizes, pads/crops, and normalises images (plus boxes/masks) for the chosen model(s).", "Matches exact pretrained model expectations (e.g., ImageNet mean/std, YOLO 640 pad)."),
    # Text
    "loader_and_setup": ("Loads text source, detects task/columns/groups, and profiles basic text stats.", "Establishes task schema (classification, multi-label, QA, NER, etc.) upfront."),
    "cleaning": ("Cleans HTML, links, emails, mojibake, emojis, hidden chars, and odd spaces.", "Normalizes messy web/social text while keeping 'text_raw' intact."),
    "samples_dedup_conflicts": ("Shows samples/vocab/language, drops exact duplicates, resolves conflicts, clusters near-dups.", "Stops duplicate/paraphrased texts from leaking across splits."),
    "split_quality_missing": ("Flags too-short/long, gibberish, and wrong-language texts, handles missing labels, and splits.", "Ensures clean, in-domain text and leakage-free train/val/test partitions."),
    "preprocess_per_model": ("Tokenizes for Transformers, fits TF-IDF/Count on Train, or builds RNN sequences.", "Prepares model-ready matrices/JSONL strictly without test-set leakage."),
    "llm_final_audit": ("ChatGroq performs a final grounded end-to-end audit of all logs and config.", "Confirms every stage passed without unaddressed warnings or leakage."),
}


def _step_why(node_name: str, modality: str) -> tuple[str, str]:
    key = "loader_img" if (node_name == "loader" and modality == "Image") else node_name
    return STEP_EXPLANATIONS.get(key, ("Executes pipeline stage.", "Advances dataset toward modeling readiness."))


def _extract_tabular_findings(artifacts: dict, logs: str) -> dict:
    """Parse null columns, outlier columns, and feature selection details from config/plans/logs."""
    findings = {"null_rows": [], "outlier_rows": [], "fe_rows": [], "dropped_rows": []}
    cfg = {}
    cfg_path = artifacts.get("config_path", "")
    if cfg_path and Path(cfg_path).exists():
        try:
            cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        except Exception:
            pass

    # 1. Nulls from imputation_plan.json + initial missing counts from logs
    init_miss = {}
    m_block = re.search(r"Missing values per column on Train split:\s*\n(.*?)\ndtype:", logs, re.DOTALL)
    if m_block:
        for line in m_block.group(1).splitlines():
            parts = line.strip().rsplit(None, 1)
            if len(parts) == 2 and parts[1].isdigit():
                init_miss[parts[0].strip()] = int(parts[1])

    imp_path = cfg.get("imputation_plan", "")
    if imp_path and Path(imp_path).exists():
        try:
            imp_plan = json.loads(Path(imp_path).read_text(encoding="utf-8"))
            for col, rule in imp_plan.items():
                act = rule.get("action", "")
                if act == "fill_value":
                    detail = f"{rule.get('method')} = {rule.get('value')}"
                elif act == "fill_group":
                    detail = f"Grouped median by '{rule.get('group_col')}'"
                elif act == "structural":
                    detail = f"Structural -> {rule.get('structural_label')!r} (anchor: {rule.get('anchor_col')})"
                else:
                    detail = act
                findings["null_rows"].append({
                    "Column": col,
                    "Train Missing": init_miss.get(col, "—"),
                    "Action": act,
                    "Treatment Detail": detail,
                    "Indicator Added": rule.get("add_indicator", "No"),
                })
        except Exception:
            pass

    # 2. Outliers from outlier_plan.json + log flagged counts
    flagged_info = {}
    for m in re.finditer(r"'([^']+)':\s*(normal|skewed)\s*\(skew=([^)]+)\)\s*->\s*(ZSCORE|IQR)\s*fences\s*\[([^\]]+)\]\s*\|\s*(\d+)\s*flagged\s*\(([^)]+)\)", logs):
        flagged_info[m.group(1)] = {
            "Shape": m.group(2),
            "Method": m.group(4),
            "Fences": f"[{m.group(5)}]",
            "Flagged": f"{m.group(6)} ({m.group(7)})",
        }

    out_path = cfg.get("outlier_plan", "")
    capped_cols = set()
    if out_path and Path(out_path).exists():
        try:
            out_plan = json.loads(Path(out_path).read_text(encoding="utf-8"))
            for col, bounds in out_plan.get("univariate_caps", {}).items():
                capped_cols.add(col)
                info = flagged_info.get(col, {})
                findings["outlier_rows"].append({
                    "Column": col,
                    "Shape": info.get("Shape", "—"),
                    "Method": info.get("Method", "Fence"),
                    "Fences": info.get("Fences", f"[{bounds.get('lo'):.4g}, {bounds.get('hi'):.4g}]"),
                    "Flagged": info.get("Flagged", "—"),
                    "Action": "Capped to fences",
                })
        except Exception:
            pass
    for col, info in flagged_info.items():
        if col not in capped_cols:
            findings["outlier_rows"].append({
                "Column": col,
                **info,
                "Action": "Kept / Dropped / NaN (see log)",
            })

    # 3. Engineered & Dropped features
    for fe in cfg.get("engineered_features", []):
        findings["fe_rows"].append({
            "Feature": fe.get("name", ""),
            "Formula": fe.get("expr", ""),
            "Why": fe.get("why", ""),
        })
    for col in cfg.get("dropped_features", []):
        findings["dropped_rows"].append({"Column": col})

    return findings


# ---------------------------------------------------------------------------
# 2. THREAD PERSISTENCE HELPERS
# ---------------------------------------------------------------------------
def _new_thread(title: str = "New Conversation", modality: str = "Tabular") -> dict:
    tid = str(uuid.uuid4())[:8]
    return {
        "id": tid,
        "title": title,
        "modality": modality,
        "created_at": datetime.now().strftime("%b %d, %H:%M"),
        "messages": [
            {
                "role": "assistant",
                "content": (
                    "Hello! Choose a **Tabular**, **Image**, or **Text** dataset on the left (or enter a path), "
                    "select **Autonomous** or **Interactive** mode, and click **Run Pipeline**. "
                    "I will stream every step, show what the LLM is thinking/auditing, and display all outputs."
                ),
            }
        ],
        "steps_history": [],
        "logs": "",
        "artifacts": {},
    }


def load_threads() -> dict[str, dict]:
    if THREADS_FILE.exists():
        try:
            data = json.loads(THREADS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data:
                return data
        except Exception:
            pass
    t = _new_thread("Session 1", "Tabular")
    return {t["id"]: t}


def save_threads(threads: dict[str, dict]) -> None:
    try:
        THREADS_FILE.write_text(json.dumps(threads, indent=2, default=str), encoding="utf-8")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 3. SMART AUTO-INPUT FOR AUTONOMOUS MODE
# ---------------------------------------------------------------------------
def _smart_auto_answer(prompt: str, modality: str, target_hint: str = "", task_hint: str = "") -> str:
    p = prompt.lower()
    if modality == "Tabular":
        if "action?" in p and "k = keep" in p:
            return "c"
        if "remove these" in p and "a = all" in p:
            return "a"
        if "based on eda findings" in p:
            return "n"
        if "brief 1-" in p or "description" in p:
            return "Tabular dataset"
        if "chronological" in p or "ordered" in p:
            return "n"
        if "(y/n)" in p or "approve?" in p:
            return "y"
        return ""
    if modality == "Image":
        if "task?" in p:
            return task_hint or "c"
        if "quality filter." in p:
            return "a"
        if "missing annotations:" in p:
            return "d"
        if "which pretrained model" in p:
            return "resnet50"
        if "ordered in time" in p or "sensitive" in p or "personal data" in p:
            return "n"
        if "cloud llm see" in p or "continue" in p:
            return "y"
        if "one line describing" in p:
            return "Image benchmark dataset"
        return ""
    # Text
    if "task?" in p:
        return task_hint or "c"
    if "multi-label format?" in p:
        return "d"
    if "delimiter" in p or "separator" in p:
        return "|"
    if "model family?" in p:
        return "l"
    if "language(s)" in p:
        return "en"
    if "validation share" in p or "test share" in p:
        return "15"
    if "personal data" in p or "sensitive content" in p:
        return "n"
    if "cloud llm see" in p or "continue" in p:
        return "y"
    if "one line describing" in p:
        return "Text dataset"
    if "cleaning steps:" in p:
        return "a"
    if "empty or unreadable" in p or "bad texts:" in p or "missing labels:" in p:
        return "d"
    if "near-duplicates:" in p:
        return "t"
    if "classic ml vectorizer" in p:
        return "t"
    if "belong together" in p or "ordered in time" in p or "order matter" in p:
        return "n"
    return ""


# ---------------------------------------------------------------------------
# 4. BACKGROUND PIPELINE RUNNER WITH LIVE QUEUE STREAMING
# ---------------------------------------------------------------------------
class _QueueWriter(io.TextIOBase):
    def __init__(self, event_q: queue.Queue):
        self.q = event_q
        self._buf = ""

    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self.q.put(("log", line))
        return len(s)

    def flush(self) -> None:
        if self._buf:
            self.q.put(("log", self._buf))
            self._buf = ""


def run_pipeline_worker(
    modality: str,
    data_path: str,
    target_col: str,
    auto_mode: bool,
    thread_id: str,
    event_q: queue.Queue,
    reply_q: queue.Queue,
):
    orig_stdout = sys.stdout
    orig_input = builtins.input
    writer = _QueueWriter(event_q)
    sys.stdout = writer

    def ui_input(prompt: str = "") -> str:
        if auto_mode:
            ans = _smart_auto_answer(prompt, modality, target_hint=target_col)
            event_q.put(("log", f"{prompt} [AUTO -> {ans!r}]"))
            return ans
        event_q.put(("prompt", prompt))
        ans = reply_q.get()  # Wait for user reply from Streamlit UI
        event_q.put(("log", f"{prompt} [USER -> {ans!r}]"))
        return ans

    builtins.input = ui_input
    set_autonomous_mode(auto_mode and modality == "Tabular")

    try:
        if modality == "Tabular":
            graph = build_pipeline_graph()
            initial_state = {
                "dataset_path": data_path,
                "target_col": target_col,
                "config_path": "",
                "current_path": "",
                "null_log": "",
                "null_check_ok": False,
                "outlier_log": "",
                "outlier_check_ok": False,
                "feature_log": "",
                "selection_log": "",
                "eda_findings_path": "",
                "fe_eda_iteration": 0,
                "final_train_path": "",
                "final_test_path": "",
            }
        elif modality == "Image":
            graph = build_image_pipeline_graph()
            initial_state = {
                "root_dir": data_path,
                "config_path": "",
                "manifest_path": "",
                "workers": 4,
                "tensors": False,
                "show_plots": False,
                "setup_log": "",
                "broken_log": "",
                "conflict_log": "",
                "duplicate_log": "",
                "quality_read_log": "",
                "quality_filter_log": "",
                "labels_log": "",
                "split_log": "",
                "preprocess_log": "",
                "llm_audit_verdict": "",
                "llm_audit_ok": False,
            }
        else:
            graph = build_text_pipeline_graph()
            initial_state = {
                "source_path": data_path,
                "config_path": "",
                "manifest_path": "",
                "setup_log": "",
                "clean_log": "",
                "dedup_log": "",
                "finalize_log": "",
                "preprocess_log": "",
                "step_verdicts": {},
                "llm_audit_verdict": "",
                "llm_audit_ok": False,
            }

        cfg = {"configurable": {"thread_id": f"ui_{thread_id}_{int(time.time())}"}}
        final_state = dict(initial_state)

        for update in graph.stream(initial_state, config=cfg, stream_mode="updates"):
            for node_name, node_out in update.items():
                if isinstance(node_out, dict):
                    final_state.update(node_out)
                label = STEP_LABELS.get(node_name, f"Running {node_name}...")
                event_q.put(("step", node_name, label, node_out))

        writer.flush()
        event_q.put(("done", final_state))
    except Exception as err:
        writer.flush()
        event_q.put(("error", str(err)))
    finally:
        sys.stdout = orig_stdout
        builtins.input = orig_input
        set_autonomous_mode(False)


# ---------------------------------------------------------------------------
# 5. STREAMLIT UI LAYOUT
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Antigravity Data Agent Studio",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle Gemini-inspired dark/clean styling
st.markdown(
    """
    <style>
    .step-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 14px;
        background: #eef2ff;
        color: #1e3a8a;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 2px 4px 2px 0;
    }
    .verdict-pass { color: #166534; font-weight: 700; }
    .verdict-warn { color: #b45309; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize session state
if "threads" not in st.session_state:
    st.session_state.threads = load_threads()
if "active_tid" not in st.session_state or st.session_state.active_tid not in st.session_state.threads:
    st.session_state.active_tid = next(iter(st.session_state.threads))
if "runner" not in st.session_state:
    st.session_state.runner = None  # Holds active background thread & queues

threads = st.session_state.threads
active_thread = threads[st.session_state.active_tid]

# ---------------- SIDEBAR: GEMINI-STYLE CONVERSATIONS & CONFIG ----------------
with st.sidebar:
    st.title("✨ Data Agent Studio")
    if st.button("➕ New Conversation", use_container_width=True, type="primary"):
        nt = _new_thread(f"Chat {len(threads) + 1}", active_thread.get("modality", "Tabular"))
        threads[nt["id"]] = nt
        st.session_state.active_tid = nt["id"]
        save_threads(threads)
        st.rerun()

    st.markdown("### 💬 Conversations")
    icons = {"Tabular": "📊", "Image": "🖼️", "Text": "📝"}
    for tid, tdata in list(threads.items())[::-1]:
        col_btn, col_del = st.columns([5, 1])
        prefix = "▶ " if tid == st.session_state.active_tid else ""
        label = f"{prefix}{icons.get(tdata['modality'], '💬')} {tdata['title']}"
        if col_btn.button(label, key=f"sel_{tid}", use_container_width=True):
            st.session_state.active_tid = tid
            st.rerun()
        if len(threads) > 1 and col_del.button("🗑", key=f"del_{tid}"):
            del threads[tid]
            if st.session_state.active_tid == tid:
                st.session_state.active_tid = next(iter(threads))
            save_threads(threads)
            st.rerun()

    st.divider()
    st.markdown("### ⚙️ Pipeline Settings")
    modality = st.selectbox(
        "Modality",
        ["Tabular", "Image", "Text"],
        index=["Tabular", "Image", "Text"].index(active_thread.get("modality", "Tabular")),
    )
    active_thread["modality"] = modality

    # Quick-pick existing datasets in workspace
    sample_options = []
    if modality == "Tabular":
        sample_options = [str(p) for p in list(BASE_DIR.glob("*.csv")) + list((BASE_DIR / "data").glob("*.csv")) if p.exists()]
    elif modality == "Text":
        sample_options = [str(p) for p in (BASE_DIR / "data_text").glob("*.csv") if p.exists()]

    picked_sample = st.selectbox("Detected datasets", ["(Custom path / Upload)"] + sample_options)
    uploaded = st.file_uploader("Or upload CSV / TXT / JSONL", type=["csv", "tsv", "txt", "jsonl"])

    if uploaded is not None:
        up_path = UPLOAD_DIR / uploaded.name
        up_path.write_bytes(uploaded.getvalue())
        default_data_path = str(up_path)
    elif picked_sample != "(Custom path / Upload)":
        default_data_path = picked_sample
    else:
        default_data_path = ""

    data_path = st.text_input(
        "Dataset Path (CSV file or Image folder)",
        value=default_data_path,
        placeholder="e.g. train.csv or data_text/imdb_sample.csv",
    )

    target_col = ""
    if modality == "Tabular":
        target_col = st.text_input("Target Column (Tabular)", placeholder="e.g. SalePrice or Class variable")

    exec_mode = st.radio(
        "Execution Mode",
        ["Autonomous (--auto)", "Interactive (Human-in-the-Loop)"],
        index=0,
    )
    auto_mode = exec_mode.startswith("Autonomous")

    run_clicked = st.button("🚀 Run Pipeline", use_container_width=True, type="primary", disabled=not bool(data_path.strip()))

# ---------------- MAIN AREA: CONVERSATION & LIVE THINKING ----------------
st.header(f"{icons.get(modality, '✨')} {active_thread['title']} — {modality} Agent")

# Launch background runner when Run Pipeline is clicked
if run_clicked and st.session_state.runner is None:
    ds_name = Path(data_path).name or modality
    active_thread["title"] = f"{ds_name}"
    active_thread["steps_history"] = []
    active_thread["logs"] = ""
    active_thread["artifacts"] = {}
    active_thread["messages"].append({"role": "user", "content": f"Run **{modality}** pipeline on `{data_path}` (`{exec_mode}`)"})
    save_threads(threads)

    eq, rq = queue.Queue(), queue.Queue()
    worker = threading.Thread(
        target=run_pipeline_worker,
        args=(modality, data_path, target_col, auto_mode, active_thread["id"], eq, rq),
        daemon=True,
    )
    st.session_state.runner = {
        "thread_id": active_thread["id"],
        "eq": eq,
        "rq": rq,
        "worker": worker,
        "current_label": "Initializing LangGraph pipeline...",
        "pending_prompt": None,
        "steps": [],
        "logs": [],
    }
    worker.start()
    st.rerun()

# Render chat history
for msg in active_thread["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Active execution live status box (Gemini-style "Thinking / Performing ...")
runner = st.session_state.runner
if runner and runner["thread_id"] == active_thread["id"]:
    # Drain queued events
    finished_state = None
    error_msg = None
    while not runner["eq"].empty():
        ev = runner["eq"].get_nowait()
        kind = ev[0]
        if kind == "log":
            runner["logs"].append(ev[1])
        elif kind == "step":
            _, node_name, label, node_out = ev
            runner["current_label"] = label
            runner["steps"].append({"node": node_name, "label": label, "out": node_out})
        elif kind == "prompt":
            runner["pending_prompt"] = ev[1]
        elif kind == "done":
            finished_state = ev[1]
        elif kind == "error":
            error_msg = ev[1]

    with st.status(runner["current_label"], expanded=True) as status_box:
        for s in runner["steps"]:
            what_txt, why_txt = _step_why(s["node"], modality)
            st.markdown(f"✅ **{s['label']}** (`{s['node']}`)")
            st.caption(f"**What:** {what_txt} | **Why:** {why_txt}")
            out = s["out"]
            if isinstance(out, dict):
                if s["node"] == "null_handler" and out.get("null_log"):
                    st.info(str(out["null_log"])[:600])
                if s["node"] == "outlier_handler" and out.get("outlier_log"):
                    st.info(str(out["outlier_log"])[:600])
                for k in ("llm_audit_verdict", "null_log", "outlier_log"):
                    if k != "null_log" and k != "outlier_log" and out.get(k) and ("PASS" in str(out[k]) or "WARN" in str(out[k]) or "REVIEW" in str(out[k])):
                        st.info(str(out[k]))
                if out.get("step_verdicts"):
                    last_k = list(out["step_verdicts"].keys())[-1]
                    st.caption(f"LLM Verification ({last_k}): {out['step_verdicts'][last_k]}")

        if runner["pending_prompt"]:
            st.warning(f"**Human Input Required:** {runner['pending_prompt']}")
            with st.form("human_reply_form", clear_on_submit=True):
                reply_val = st.text_input("Your answer:", key="human_reply_input")
                if st.form_submit_button("Send Answer"):
                    runner["rq"].put(reply_val.strip())
                    runner["pending_prompt"] = None
                    st.rerun()

        if runner["logs"]:
            with st.expander("Live Execution Logs", expanded=False):
                st.code("\n".join(runner["logs"][-80:]), language="text")

    if finished_state is not None:
        status_box.update(label="✅ Pipeline Completed!", state="complete", expanded=False)
        active_thread["steps_history"] = runner["steps"]
        active_thread["logs"] = "\n".join(runner["logs"])
        active_thread["artifacts"] = finished_state
        summary = f"✅ **{modality} Pipeline Finished!**\n\n"
        if finished_state.get("llm_audit_verdict"):
            summary += f"**LLM Audit:** {finished_state['llm_audit_verdict']}\n\n"
        if finished_state.get("final_train_path"):
            summary += f"- **Train:** `{finished_state['final_train_path']}`\n- **Test:** `{finished_state['final_test_path']}`"
        elif finished_state.get("manifest_path"):
            summary += f"- **Manifest:** `{finished_state['manifest_path']}`\n- **Config:** `{finished_state.get('config_path')}`"
        active_thread["messages"].append({"role": "assistant", "content": summary})
        st.session_state.runner = None
        save_threads(threads)
        st.rerun()
    elif error_msg is not None:
        status_box.update(label="❌ Pipeline Error", state="error", expanded=True)
        active_thread["logs"] = "\n".join(runner["logs"])
        active_thread["messages"].append({"role": "assistant", "content": f"❌ **Pipeline Error:** `{error_msg}`"})
        st.session_state.runner = None
        save_threads(threads)
        st.rerun()
    elif not runner["pending_prompt"]:
        time.sleep(0.8)
        st.rerun()

# ---------------- ARTIFACTS, PLOTS & DATA PREVIEW ----------------
artifacts = active_thread.get("artifacts") or {}
if artifacts:
    with st.expander("📁 Pipeline Outputs, Null/Outlier Findings & Data Previews", expanded=True):
        tab_findings, tab_steps, tab_data, tab_plots, tab_logs = st.tabs([
            "🔍 Nulls, Outliers & Findings",
            "🧭 Steps (What & Why)",
            "📊 Dataset Previews",
            "🖼️ Plots & Sheets",
            "📜 Full Logs",
        ])

        with tab_findings:
            if modality == "Tabular":
                tf = _extract_tabular_findings(artifacts, active_thread.get("logs", ""))
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Columns with Nulls", len(tf["null_rows"]))
                c2.metric("Columns with Outliers", len(tf["outlier_rows"]))
                c3.metric("Features Engineered", len(tf["fe_rows"]))
                c4.metric("Features Dropped", len(tf["dropped_rows"]))

                st.markdown("#### 🩹 Missing Values Detected & Treated")
                if tf["null_rows"]:
                    st.dataframe(pd.DataFrame(tf["null_rows"]), use_container_width=True, hide_index=True)
                else:
                    st.success("No missing values detected in this dataset.")

                st.markdown("#### 📐 Outliers Detected & Treated")
                if tf["outlier_rows"]:
                    st.dataframe(pd.DataFrame(tf["outlier_rows"]), use_container_width=True, hide_index=True)
                else:
                    st.success("No univariate outliers flagged beyond fences.")

                if tf["fe_rows"]:
                    st.markdown("#### 🧠 Features Engineered (CV-Approved)")
                    st.dataframe(pd.DataFrame(tf["fe_rows"]), use_container_width=True, hide_index=True)
                if tf["dropped_rows"]:
                    st.markdown("#### 🎯 Features Pruned by Feature Selector")
                    st.write(", ".join(f"`{r['Column']}`" for r in tf["dropped_rows"]))
            else:
                st.markdown("#### Pipeline Findings Summary")
                for label, key in [
                    ("Setup", "setup_log"),
                    ("Broken / Cleaning", "broken_log" if modality == "Image" else "clean_log"),
                    ("Duplicates & Conflicts", "duplicate_log" if modality == "Image" else "dedup_log"),
                    ("Quality / Split", "quality_filter_log" if modality == "Image" else "finalize_log"),
                    ("Preprocess", "preprocess_log"),
                ]:
                    if artifacts.get(key):
                        st.markdown(f"**{label}:**")
                        st.info(str(artifacts[key]))

        with tab_steps:
            for s in active_thread.get("steps_history", []):
                what_txt, why_txt = _step_why(s["node"], modality)
                st.markdown(f"<span class='step-pill'>{s['node']}</span> **{s['label']}**", unsafe_allow_html=True)
                st.markdown(f"- **What:** {what_txt}\n- **Why:** {why_txt}")
            if artifacts.get("step_verdicts"):
                st.markdown("#### Per-Step LLM Verifications")
                for k, v in artifacts["step_verdicts"].items():
                    st.write(f"- **{k}**: {v}")
            if artifacts.get("llm_audit_verdict"):
                st.success(f"**Final LLM Audit:** {artifacts['llm_audit_verdict']}")

        with tab_data:
            for label, key in [("Final Train", "final_train_path"), ("Final Test", "final_test_path"), ("Manifest", "manifest_path")]:
                p = artifacts.get(key)
                if p and Path(p).exists():
                    st.markdown(f"**{label}:** `{p}`")
                    df_prev = pd.read_csv(p, nrows=50)
                    st.dataframe(df_prev, use_container_width=True)
                    st.download_button(
                        f"⬇️ Download {label} CSV",
                        data=Path(p).read_bytes(),
                        file_name=Path(p).name,
                        mime="text/csv",
                        key=f"dl_{active_thread['id']}_{key}",
                    )

        with tab_plots:
            imgs = []
            if modality == "Tabular" and EDA_DIR.exists():
                imgs = sorted(EDA_DIR.glob("*.png"), key=lambda x: x.stat().st_mtime, reverse=True)[:12]
            elif modality == "Image":
                img_out = BASE_DIR / "outputs" / "image"
                if img_out.exists():
                    imgs = sorted(img_out.rglob("*.png"), key=lambda x: x.stat().st_mtime, reverse=True)[:12]
            if imgs:
                cols = st.columns(2)
                for idx, img_p in enumerate(imgs):
                    cols[idx % 2].image(str(img_p), caption=img_p.name, use_container_width=True)
            else:
                st.info("No diagnostic PNG plots found for this run.")

        with tab_logs:
            st.code(active_thread.get("logs", "No logs recorded."), language="text")

# ---------------- FOLLOW-UP CHAT WITH GROQ LLM ----------------
user_chat = st.chat_input("Ask the Data Agent about this dataset, steps, or next modeling steps...")
if user_chat:
    active_thread["messages"].append({"role": "user", "content": user_chat})
    with st.chat_message("user"):
        st.markdown(user_chat)

    with st.chat_message("assistant"):
        with st.spinner("🤖 LLM thinking..."):
            context_snippet = active_thread.get("logs", "")[-3500:]
            prompt = (
                f"You are Antigravity Data Agent ({modality} pipeline).\n"
                f"Context from this conversation's pipeline run:\n{context_snippet}\n\n"
                f"User question: {user_chat}\n"
                "Answer concisely and accurately based on the observed pipeline outputs."
            )
            try:
                reply = GROQ_LLM.invoke(prompt).content
            except Exception as err:
                reply = f"Could not reach Groq LLM: {err}"
            st.markdown(reply)
    active_thread["messages"].append({"role": "assistant", "content": reply})
    save_threads(threads)

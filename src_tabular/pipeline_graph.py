"""
=============================================================================
MODULE 10: LANGGRAPH PIPELINE & AGENT GRAPH (src/pipeline_graph.py)
=============================================================================
PURPOSE:
  Orchestrates the entire cleaning, engineering, and auditing lifecycle into an
  executable, stateful LangGraph StateGraph.

GRAPH TOPOLOGY:
  START
    │
    ▼
  loader ──▶ duplicates ──▶ fix_dtypes ──▶ fe_setup (split & leak check)
                                                    │
                                                    ▼
                                              null_handler
                                                    │
                                                    ▼
                                             llm_null_check (ChatGroq Auditor)
                                                    │
                                                    ▼
                                             outlier_handler
                                                    │
                                                    ▼
                                            llm_outlier_check (ChatGroq Auditor)
                                                    │
                                                    ▼
  ┌──────────────────────────────────────── fe_create (FE-1)
  │                                                 │
  │                                                 ▼
  │                                          select_features
  │                                                 │
  │                                                 ▼
  └── (feedback loop if EDA reveals issues) ◄─ run_eda
                                                    │
                                             (done / approved)
                                                    ▼
                                             return_dataset
                                                    │
                                                    ▼
                                                   END
=============================================================================
"""

import json
from pathlib import Path
from typing import TypedDict, Any
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import SystemMessage, HumanMessage

from src_tabular.config import OUT_DIR, GROQ_LLM, ask_human
from src_tabular.loader_dedup import load_dataset, remove_duplicates_tool
from src_tabular.dtype_fixer import fix_dtypes
from src_tabular.fe_setup import fe_setup
from src_tabular.missing_handler import remove_missing
from src_tabular.outlier_handler import handle_outliers
from src_tabular.fe_creator import fe_create
from src_tabular.feature_selector import select_features
from src_tabular.eda_engine import run_eda


# ---------------------------------------------------------------------------
# 1. GRAPH STATE
# ---------------------------------------------------------------------------
class PipelineState(TypedDict):
    dataset_path: str
    target_col: str
    config_path: str
    current_path: str
    null_log: str
    null_check_ok: bool
    outlier_log: str
    outlier_check_ok: bool
    feature_log: str
    selection_log: str
    eda_findings_path: str
    fe_eda_iteration: int
    final_train_path: str
    final_test_path: str


# ---------------------------------------------------------------------------
# 2. GRAPH NODES
# ---------------------------------------------------------------------------
def loader_node(state: PipelineState) -> dict:
    path = state["dataset_path"]
    df = load_dataset(path)
    print(f"\n{'='*70}\n[STEP 1: LOADER] Loaded {df.shape[0]} rows × {df.shape[1]} cols from '{path}'\n{'='*70}")
    return {"current_path": path}


def duplicates_node(state: PipelineState) -> dict:
    path = state["current_path"]
    res = remove_duplicates_tool.invoke({"path": path})
    print(f"\n[STEP 2: DUPLICATES]\n{res}")
    clean_path = path
    if "Cleaned file:" in res:
        clean_path = res.split("Cleaned file:")[-1].strip()
    elif "Continue with:" in res:
        clean_path = res.split("Continue with:")[-1].strip()
    return {"current_path": clean_path}


def fix_dtypes_node(state: PipelineState) -> dict:
    """Run dtype fixer before fe_setup so profiling inspects clean numbers."""
    path = state["current_path"]
    res = fix_dtypes.invoke({"path": path})
    print(f"\n[STEP 3: FIX_DTYPES]\n{res}")
    typed_path = path
    for line in res.splitlines():
        if line.startswith("Typed file:"):
            typed_path = line.split("Typed file:")[-1].strip()
    return {"current_path": typed_path}


def fe_setup_node(state: PipelineState) -> dict:
    path = state["current_path"]
    target = state.get("target_col", "")
    res = fe_setup.invoke({"path": path, "target": target})
    print(f"\n[STEP 4: FE_SETUP & SPLIT]\n{res}")
    cfg_path = ""
    for line in res.splitlines():
        if line.startswith("Config:"):
            cfg_path = line.split("Config:")[-1].strip()
    return {"config_path": cfg_path}


def null_handler_node(state: PipelineState) -> dict:
    cfg_path = state["config_path"]
    res = remove_missing.invoke({"path": cfg_path})
    print(f"\n[STEP 5: NULL_HANDLER]\n{res}")
    for line in res.splitlines():
        if line.startswith("Config:"):
            cfg_path = line.split("Config:")[-1].strip()
    return {"null_log": res, "config_path": cfg_path}


def llm_null_check_node(state: PipelineState) -> dict:
    cfg = json.loads(Path(state["config_path"]).read_text())
    import pandas as pd
    df = pd.read_csv(cfg["train"])
    remaining_nulls = df.isnull().sum()
    null_cols = remaining_nulls[remaining_nulls > 0]

    prompt = (
        f"You are a Senior Data Auditor reviewing missing-value imputation on a tabular dataset.\n"
        f"Shape after treatment: {df.shape[0]} rows × {df.shape[1]} columns (Train split).\n"
        f"Remaining missing values:\n{null_cols.to_string() if len(null_cols) > 0 else 'None (0 missing)'}\n\n"
        f"Imputation log:\n{state.get('null_log', '')[:3000]}\n\n"
        f"STRICT GROUNDING RULE: Cite ONLY exact counts, column names, and actions explicitly present in the stats "
        f"and log above. Do NOT invent unprinted numbers or missing columns.\n"
        f"Provide your audit verdict: Start with either 'VERDICT: PASS' or 'VERDICT: REVIEW' "
        f"followed by a 1-sentence grounded rationale."
    )
    try:
        res = GROQ_LLM.invoke([
            SystemMessage(content="You audit tabular cleaning steps strictly and concisely."),
            HumanMessage(content=prompt)
        ])
        verdict_text = res.content.strip()
    except Exception as e:
        verdict_text = f"VERDICT: REVIEW (Auditor warning: {e})"

    passed = "PASS" in verdict_text.upper()
    print(f"\n[STEP 6: LLM_NULL_CHECK] {'✅' if passed else '⚠️'}\n{verdict_text}")
    return {"null_check_ok": passed}


def outlier_handler_node(state: PipelineState) -> dict:
    cfg_path = state["config_path"]
    cfg = json.loads(Path(cfg_path).read_text())
    target = cfg.get("target", "")
    res = handle_outliers.invoke({
        "path": cfg_path,
        "exclude": [target] if target else []
    })
    print(f"\n[STEP 7: OUTLIER_HANDLER]\n{res}")
    for line in res.splitlines():
        if line.startswith("Config:"):
            cfg_path = line.split("Config:")[-1].strip()
    return {"outlier_log": res, "config_path": cfg_path}


def llm_outlier_check_node(state: PipelineState) -> dict:
    cfg = json.loads(Path(state["config_path"]).read_text())
    import pandas as pd
    df = pd.read_csv(cfg["train"])
    num_cols = df.select_dtypes("number").columns[:30]
    desc = df[num_cols].describe().loc[["min", "mean", "max"]].round(2).T

    prompt = (
        f"You are a Senior Data Auditor reviewing outlier treatment on a tabular dataset.\n"
        f"Dataset rows remaining: {df.shape[0]} | Columns: {df.shape[1]}.\n"
        f"Numeric feature stats (min / mean / max):\n{desc.to_string()}\n\n"
        f"Outlier treatment log:\n{state.get('outlier_log', '')[:3000]}\n\n"
        f"STRICT GROUNDING RULE: Cite ONLY exact column names, fence bounds, and counts explicitly present in the "
        f"stats and log above. Do NOT invent unprinted values or columns.\n"
        f"Confirm whether outlier treatment was reasonable without destroying genuine signal.\n"
        f"Start with either 'VERDICT: PASS' or 'VERDICT: REVIEW' followed by a 1-sentence grounded rationale."
    )
    try:
        res = GROQ_LLM.invoke([
            SystemMessage(content="You audit tabular cleaning steps strictly and concisely."),
            HumanMessage(content=prompt)
        ])
        verdict_text = res.content.strip()
    except Exception as e:
        verdict_text = f"VERDICT: REVIEW (Auditor warning: {e})"

    passed = "PASS" in verdict_text.upper()
    print(f"\n[STEP 8: LLM_OUTLIER_CHECK] {'✅' if passed else '⚠️'}\n{verdict_text}")
    return {"outlier_check_ok": passed}


def fe_create_node(state: PipelineState) -> dict:
    cfg_path = state["config_path"]
    res = fe_create.invoke({"config_path": cfg_path})
    print(f"\n[STEP 9: FE_CREATE (FE-1)]\n{res}")
    for line in res.splitlines():
        if line.startswith("Config:"):
            cfg_path = line.split("Config:")[-1].strip()
    return {"feature_log": res, "config_path": cfg_path}


def select_features_node(state: PipelineState) -> dict:
    cfg_path = state["config_path"]
    res = select_features.invoke({"path": cfg_path})
    print(f"\n[STEP 10: SELECT_FEATURES]\n{res}")
    for line in res.splitlines():
        if line.startswith("Config:"):
            cfg_path = line.split("Config:")[-1].strip()
    return {"selection_log": res, "config_path": cfg_path}


def eda_node(state: PipelineState) -> dict:
    cfg_path = state["config_path"]
    res = run_eda.invoke({"path": cfg_path, "show": False})
    print(f"\n[STEP 11: RUN_EDA]\n{res}")
    findings_path = ""
    for line in res.splitlines():
        if line.startswith("Findings:"):
            findings_path = line.split("Findings:")[-1].strip()
    iteration = state.get("fe_eda_iteration", 0) + 1
    return {"eda_findings_path": findings_path, "fe_eda_iteration": iteration}


def fe_eda_feedback_router(state: PipelineState) -> str:
    iteration = state.get("fe_eda_iteration", 1)
    if iteration >= 2:
        print("\n[ROUTER] FE ↔ EDA iteration cap reached (2 loops). Proceeding to return.")
        return "return_dataset"

    findings_file = state.get("eda_findings_path", "")
    flags = []
    if findings_file and Path(findings_file).exists():
        findings = json.loads(Path(findings_file).read_text())
        flags = findings.get("flags", [])

    print("\n" + "=" * 60)
    print("EDA REVIEW & FEEDBACK GATE")
    print("=" * 60)
    if flags:
        print("EDA highlighted these observations:")
        for f in flags[:6]:
            print(f"  • {f}")

    ans = ask_human(
        "Based on EDA findings, would you like to engineer additional features or adjust? (y = loop to FE, n = finalize dataset)",
        {"y", "n"}
    )
    if ans == "y":
        print("[ROUTER] Feedback loop accepted: returning to fe_create...")
        return "fe_create"

    print("[ROUTER] Finalizing dataset...")
    return "return_dataset"


def return_dataset_node(state: PipelineState) -> dict:
    cfg = json.loads(Path(state["config_path"]).read_text())
    import pandas as pd
    train_df = pd.read_csv(cfg["train"])
    test_df = pd.read_csv(cfg["test"])

    out_dir = Path(OUT_DIR)
    out_dir.mkdir(exist_ok=True)
    stem = Path(state["dataset_path"]).stem
    final_tr = out_dir / f"{stem}_final_train.csv"
    final_te = out_dir / f"{stem}_final_test.csv"

    train_df.to_csv(final_tr, index=False)
    test_df.to_csv(final_te, index=False)

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"Final Train Data: {final_tr} ({train_df.shape[0]} rows × {train_df.shape[1]} cols)")
    print(f"Final Test Data:  {final_te} ({test_df.shape[0]} rows × {test_df.shape[1]} cols)")
    print(f"Final Config:     {state['config_path']}")
    print("=" * 70 + "\n")

    return {
        "final_train_path": str(final_tr),
        "final_test_path": str(final_te)
    }


# ---------------------------------------------------------------------------
# 3. BUILD GRAPH
# ---------------------------------------------------------------------------
def build_pipeline_graph():
    builder = StateGraph(PipelineState)

    builder.add_node("loader", loader_node)
    builder.add_node("duplicates", duplicates_node)
    builder.add_node("fix_dtypes", fix_dtypes_node)
    builder.add_node("fe_setup", fe_setup_node)
    builder.add_node("null_handler", null_handler_node)
    builder.add_node("llm_null_check", llm_null_check_node)
    builder.add_node("outlier_handler", outlier_handler_node)
    builder.add_node("llm_outlier_check", llm_outlier_check_node)
    builder.add_node("fe_create", fe_create_node)
    builder.add_node("select_features", select_features_node)
    builder.add_node("eda", eda_node)
    builder.add_node("return_dataset", return_dataset_node)

    # Linear flow
    builder.add_edge(START, "loader")
    builder.add_edge("loader", "duplicates")
    builder.add_edge("duplicates", "fix_dtypes")
    builder.add_edge("fix_dtypes", "fe_setup")
    builder.add_edge("fe_setup", "null_handler")
    builder.add_edge("null_handler", "llm_null_check")
    builder.add_edge("llm_null_check", "outlier_handler")
    builder.add_edge("outlier_handler", "llm_outlier_check")
    builder.add_edge("llm_outlier_check", "fe_create")
    builder.add_edge("fe_create", "select_features")
    builder.add_edge("select_features", "eda")

    # Bidirectional FE <-> EDA Feedback Loop
    builder.add_conditional_edges(
        "eda",
        fe_eda_feedback_router,
        {
            "fe_create": "fe_create",
            "return_dataset": "return_dataset"
        }
    )

    builder.add_edge("return_dataset", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)

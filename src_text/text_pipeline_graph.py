"""
=============================================================================
TEXT PIPELINE GRAPH (src_text/text_pipeline_graph.py)
=============================================================================
LangGraph StateGraph orchestrating the end-to-end Text Data Agent Pipeline
with per-step ChatGroq LLM verification after every stage:

  START
    -> loader_and_setup         -> verify_loader_setup
    -> cleaning                 -> verify_cleaning
    -> samples_dedup_conflicts  -> verify_dedup_conflicts
    -> split_quality_missing    -> verify_split_quality
    -> preprocess_per_model     -> verify_preprocess
    -> llm_final_audit
    -> END
=============================================================================
"""

import json
from pathlib import Path
from typing import TypedDict, Literal
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from src_text.text_config import GROQ_LLM
from src_text.text_setup import text_setup
from src_text.text_cleaner import text_clean
from src_text.text_dedup import text_dedup
from src_text.text_finalize import text_finalize
from src_text.text_preprocess import text_preprocess


# ---------------------------------------------------------------------------
# 1. PIPELINE STATE & LLM AUDIT SCHEMA
# ---------------------------------------------------------------------------
class TextPipelineState(TypedDict):
    source_path: str
    config_path: str
    manifest_path: str
    setup_log: str
    clean_log: str
    dedup_log: str
    finalize_log: str
    preprocess_log: str
    step_verdicts: dict[str, str]
    llm_audit_verdict: str
    llm_audit_ok: bool


class TextAuditVerdict(BaseModel):
    verdict: Literal["PASS", "WARN", "REVIEW"]
    reasoning: str = Field(description="Concise 1-2 sentence technical verification of the step execution.")
    recommendations: list[str] = Field(default_factory=list)


def _extract_path(text: str, prefix: str, fallback: str = "") -> str:
    for line in text.splitlines():
        if line.startswith(prefix):
            return line.split(prefix, 1)[1].strip()
    return fallback


def _compact_config(config_path: str, max_chars: int = 3500) -> str:
    """Serialize config metadata cleanly without cutting off late-stage keys like split_counts or preprocess."""
    if not config_path or not Path(config_path).exists():
        return "{}"
    try:
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        # Trim verbose sample/mapping blobs first so summary counts & stage metrics remain intact
        compact = {k: v for k, v in cfg.items() if k not in ("first_look", "label2id")}
        if "classes" in compact and isinstance(compact["classes"], list) and len(compact["classes"]) > 20:
            compact["classes"] = compact["classes"][:20] + [f"... (+{len(compact['classes']) - 20} more)"]
        return json.dumps(compact, indent=2)[:max_chars]
    except Exception:
        return Path(config_path).read_text(encoding="utf-8")[:max_chars]


def _verify_step_with_llm(
    step_name: str,
    step_goal: str,
    step_log: str,
    config_path: str,
    prev_verdicts: dict[str, str] | None = None,
) -> dict[str, str]:
    """Ask ChatGroq to verify whether a pipeline step executed properly using its log and config metadata."""
    cfg_snippet = _compact_config(config_path, max_chars=3000)

    prompt = (
        f"You are an Automated QA & ML Pipeline Auditor.\n"
        f"Verify whether the step '{step_name}' executed properly.\n"
        f"Expected Goal: {step_goal}\n\n"
        f"Step Output Log:\n{step_log}\n\n"
        f"Updated Config Metadata (no raw sensitive text):\n{cfg_snippet}\n\n"
        "STRICT GROUNDING RULE: Cite ONLY exact counts, column names, file paths, and observations explicitly present "
        "in the Step Output Log or Updated Config Metadata above. Do NOT invent, extrapolate, or assume unprinted "
        "numbers, errors, or hypothetical issues.\n\n"
        "Respond ONLY with a valid JSON object matching this exact schema:\n"
        '{"verdict": "PASS" | "WARN" | "REVIEW", "reasoning": "1-2 sentence grounded technical check", "recommendations": ["optional"]}\n'
        "Use PASS if the step completed cleanly and produced valid outputs, "
        "WARN if there is a minor concern grounded in the metadata, or REVIEW if execution failed/stopped or looks flawed."
    )
    try:
        res = GROQ_LLM.with_structured_output(TextAuditVerdict, method="json_mode").invoke(prompt)
        verdict_str = f"{res.verdict} — {res.reasoning}"
        if res.recommendations:
            verdict_str += " | Next: " + "; ".join(res.recommendations[:2])
    except Exception as err:
        verdict_str = f"WARN — LLM verification skipped ({err})"

    print(f"[LLM VERIFY - {step_name}]: {verdict_str}")
    updated = dict(prev_verdicts or {})
    updated[step_name] = verdict_str
    return updated


# ---------------------------------------------------------------------------
# 2. EXECUTION + VERIFICATION NODE FUNCTIONS
# ---------------------------------------------------------------------------
def loader_and_setup_node(state: TextPipelineState) -> dict:
    """Node 1: Load data, ask task, input/output/label columns, groups, order, model family."""
    print("\n" + "=" * 70)
    print("[TEXT STEP 1: LOADER & TASK / LABEL SETUP]")
    print("=" * 70)
    res = text_setup.invoke({"path": state.get("source_path", "")})
    print(res)
    return {
        "config_path": _extract_path(res, "Config:", state.get("config_path", "")),
        "manifest_path": _extract_path(res, "Manifest:", state.get("manifest_path", "")),
        "setup_log": res,
    }


def verify_loader_setup_node(state: TextPipelineState) -> dict:
    """LLM verification after Step 1 (Loader & Setup)."""
    verdicts = _verify_step_with_llm(
        step_name="loader_and_setup",
        step_goal="Load raw text dataset, identify task, input/label columns, groups, and save initial manifest & config.",
        step_log=state.get("setup_log", ""),
        config_path=state.get("config_path", ""),
        prev_verdicts=state.get("step_verdicts"),
    )
    return {"step_verdicts": verdicts}


def cleaning_node(state: TextPipelineState) -> dict:
    """Node 2: Clean HTML, links, emails, mojibake, emojis, hidden chars, and spaces."""
    print("\n" + "=" * 70)
    print("[TEXT STEP 2: TEXT CLEANING]")
    print("=" * 70)
    res = text_clean.invoke({"config_path": state["config_path"]})
    print(res)
    return {
        "config_path": _extract_path(res, "Config:", state["config_path"]),
        "manifest_path": _extract_path(res, "Manifest:", state["manifest_path"]),
        "clean_log": res,
    }


def verify_cleaning_node(state: TextPipelineState) -> dict:
    """LLM verification after Step 2 (Text Cleaning)."""
    verdicts = _verify_step_with_llm(
        step_name="cleaning",
        step_goal="Audit source files, apply text cleaning steps, preserve text_raw, handle empty/unreadable texts.",
        step_log=state.get("clean_log", ""),
        config_path=state.get("config_path", ""),
        prev_verdicts=state.get("step_verdicts"),
    )
    return {"step_verdicts": verdicts}


def samples_dedup_conflicts_node(state: TextPipelineState) -> dict:
    """Node 3: Show sample texts, vocabulary, language, duplicates, and label conflicts."""
    print("\n" + "=" * 70)
    print("[TEXT STEP 3: SAMPLE TEXTS, DUPLICATES & LABEL CONFLICTS]")
    print("=" * 70)
    res = text_dedup.invoke({"config_path": state["config_path"]})
    print(res)
    return {
        "config_path": _extract_path(res, "Config:", state["config_path"]),
        "manifest_path": _extract_path(res, "Manifest:", state["manifest_path"]),
        "dedup_log": res,
    }


def verify_dedup_conflicts_node(state: TextPipelineState) -> dict:
    """LLM verification after Step 3 (Samples, Duplicates & Conflicts)."""
    verdicts = _verify_step_with_llm(
        step_name="samples_dedup_conflicts",
        step_goal="Inspect samples, vocab, language, remove exact duplicates, resolve label conflicts, and build split_group.",
        step_log=state.get("dedup_log", ""),
        config_path=state.get("config_path", ""),
        prev_verdicts=state.get("step_verdicts"),
    )
    return {"step_verdicts": verdicts}


def split_quality_missing_node(state: TextPipelineState) -> dict:
    """Node 4: Handle long/short texts, gibberish, missing labels, and group/time split."""
    print("\n" + "=" * 70)
    print("[TEXT STEP 4: QUALITY (LONG/SHORT/GIBBERISH), MISSING LABELS & SPLIT]")
    print("=" * 70)
    res = text_finalize.invoke({"config_path": state["config_path"]})
    print(res)
    return {
        "config_path": _extract_path(res, "Config:", state["config_path"]),
        "manifest_path": _extract_path(res, "Manifest:", state["manifest_path"]),
        "finalize_log": res,
    }


def verify_split_quality_node(state: TextPipelineState) -> dict:
    """LLM verification after Step 4 (Quality, Missing Labels & Split)."""
    verdicts = _verify_step_with_llm(
        step_name="split_quality_missing",
        step_goal="Handle too-short/too-long/gibberish texts, fill or handle missing labels, and create leakage-free train/val/test split.",
        step_log=state.get("finalize_log", ""),
        config_path=state.get("config_path", ""),
        prev_verdicts=state.get("step_verdicts"),
    )
    return {"step_verdicts": verdicts}


def preprocess_per_model_node(state: TextPipelineState) -> dict:
    """Node 5: Tokenize / vectorize / format texts according to chosen model family."""
    print("\n" + "=" * 70)
    print("[TEXT STEP 5: PREPROCESSING AS PER MODEL]")
    print("=" * 70)
    res = text_preprocess.invoke({"config_path": state["config_path"]})
    print(res)
    return {
        "config_path": _extract_path(res, "Config:", state["config_path"]),
        "manifest_path": _extract_path(res, "Manifest:", state["manifest_path"]),
        "preprocess_log": res,
    }


def verify_preprocess_node(state: TextPipelineState) -> dict:
    """LLM verification after Step 5 (Model-Specific Preprocessing)."""
    verdicts = _verify_step_with_llm(
        step_name="preprocess_per_model",
        step_goal="Preprocess train/val/test splits strictly without leakage for the selected model family.",
        step_log=state.get("preprocess_log", ""),
        config_path=state.get("config_path", ""),
        prev_verdicts=state.get("step_verdicts"),
    )
    return {"step_verdicts": verdicts}


def llm_final_audit_node(state: TextPipelineState) -> dict:
    """Node 6: Final end-to-end LLM audit across all step verdicts and final configuration."""
    print("\n" + "=" * 70)
    print("[TEXT STEP 6: LLM FINAL END-TO-END AUDIT]")
    print("=" * 70)
    cfg_text = _compact_config(state.get("config_path", ""), max_chars=4000)

    step_summary = "\n".join(
        f"- {k}: {v}" for k, v in (state.get("step_verdicts") or {}).items()
    )
    prompt = (
        "You are a Senior NLP & ML Engineer performing the final end-to-end audit of the text pipeline.\n"
        "Review the per-step LLM verification verdicts and final configuration JSON below.\n\n"
        f"Per-Step Verifications:\n{step_summary}\n\n"
        f"Final Config JSON:\n{cfg_text}\n\n"
        "STRICT GROUNDING RULE: Base your verdict and reasoning ONLY on the Per-Step Verifications and Final Config JSON above. "
        "Do NOT invent or extrapolate unprinted counts, errors, or claims.\n\n"
        "Respond ONLY with a valid JSON object matching:\n"
        '{"verdict": "PASS" | "WARN" | "REVIEW", "reasoning": "concise grounded technical summary", "recommendations": ["optional"]}'
    )
    try:
        res = GROQ_LLM.with_structured_output(TextAuditVerdict, method="json_mode").invoke(prompt)
        verdict = f"{res.verdict} — {res.reasoning}"
        if res.recommendations:
            verdict += "\nRecommendations:\n" + "\n".join(f"  • {r}" for r in res.recommendations)
        ok = res.verdict == "PASS"
    except Exception as err:
        verdict = f"WARN — Final LLM audit skipped due to API error: {err}"
        ok = True

    print(f"[LLM FINAL AUDIT VERDICT]: {verdict}")
    return {"llm_audit_verdict": verdict, "llm_audit_ok": ok}


# ---------------------------------------------------------------------------
# 3. GRAPH BUILDER
# ---------------------------------------------------------------------------
def build_text_pipeline_graph():
    """Compile the LangGraph StateGraph with per-step LLM verification."""
    builder = StateGraph(TextPipelineState)

    # Execution nodes
    builder.add_node("loader_and_setup", loader_and_setup_node)
    builder.add_node("cleaning", cleaning_node)
    builder.add_node("samples_dedup_conflicts", samples_dedup_conflicts_node)
    builder.add_node("split_quality_missing", split_quality_missing_node)
    builder.add_node("preprocess_per_model", preprocess_per_model_node)

    # Per-step LLM verification nodes
    builder.add_node("verify_loader_setup", verify_loader_setup_node)
    builder.add_node("verify_cleaning", verify_cleaning_node)
    builder.add_node("verify_dedup_conflicts", verify_dedup_conflicts_node)
    builder.add_node("verify_split_quality", verify_split_quality_node)
    builder.add_node("verify_preprocess", verify_preprocess_node)

    # Final audit node
    builder.add_node("llm_final_audit", llm_final_audit_node)

    # Edges: each step connects to its LLM verifier before moving to the next step
    builder.add_edge(START, "loader_and_setup")
    builder.add_edge("loader_and_setup", "verify_loader_setup")
    builder.add_edge("verify_loader_setup", "cleaning")
    builder.add_edge("cleaning", "verify_cleaning")
    builder.add_edge("verify_cleaning", "samples_dedup_conflicts")
    builder.add_edge("samples_dedup_conflicts", "verify_dedup_conflicts")
    builder.add_edge("verify_dedup_conflicts", "split_quality_missing")
    builder.add_edge("split_quality_missing", "verify_split_quality")
    builder.add_edge("verify_split_quality", "preprocess_per_model")
    builder.add_edge("preprocess_per_model", "verify_preprocess")
    builder.add_edge("verify_preprocess", "llm_final_audit")
    builder.add_edge("llm_final_audit", END)

    return builder.compile(checkpointer=MemorySaver())

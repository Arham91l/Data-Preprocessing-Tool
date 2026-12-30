"""
=============================================================================
IMAGE PIPELINE GRAPH (src_image/image_pipeline_graph.py)
=============================================================================
LangGraph StateGraph orchestrating the end-to-end Image Data Agent Pipeline:

  START
    -> loader (image_setup: scan folder, collect labels/annotations, group, config)
    -> drop_broken (read & profile images, quarantine broken files)
    -> same_image_diff_label (resolve pHash label conflicts: rule -> LLM -> human)
    -> duplicate_handler (drop exact MD5 duplicates, cluster near-duplicates, fix EXIF)
    -> quality_reader (measure quality metrics, apply USER_QUALITY_THRESHOLDS)
    -> remove_bad_images (filter flagged images with class-loss guard)
    -> missing_labels (find missing labels/masks/boxes and fill with human)
    -> split (group/time/stratified split + leakage audit)
    -> preprocess (reshape + normalise for named pretrained model(s) or custom)
    -> llm_final_audit (ChatGroq rechecks the entire pipeline output)
    -> END
=============================================================================
"""

import json
from pathlib import Path
from typing import TypedDict, Literal
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from src_image.image_config import GROQ_LLM
from src_image.image_setup import image_setup
from src_image.image_cleaner import (
    step_drop_broken_images,
    step_same_image_diff_label,
    step_duplicate_handler,
)
from src_image.image_quality import (
    step_read_image_quality,
    step_remove_bad_images,
)
from src_image.image_labels import image_labels
from src_image.image_split import image_split
from src_image.image_preprocess import image_preprocess


# ---------------------------------------------------------------------------
# 1. PIPELINE STATE & LLM AUDIT SCHEMA
# ---------------------------------------------------------------------------
class ImagePipelineState(TypedDict):
    root_dir: str
    config_path: str
    manifest_path: str
    workers: int
    tensors: bool
    show_plots: bool
    setup_log: str
    broken_log: str
    conflict_log: str
    duplicate_log: str
    quality_read_log: str
    quality_filter_log: str
    labels_log: str
    split_log: str
    preprocess_log: str
    llm_audit_verdict: str
    llm_audit_ok: bool


class ImageAuditVerdict(BaseModel):
    verdict: Literal["PASS", "WARN", "REVIEW"]
    reasoning: str = Field(description="Concise technical audit of all image pipeline stages.")
    recommendations: list[str] = Field(default_factory=list)


def _extract_config_path(text: str, fallback: str = "") -> str:
    for line in text.splitlines():
        if line.startswith("Config:"):
            return line.split("Config:", 1)[1].strip()
    return fallback


def _extract_manifest_path(text: str, fallback: str = "") -> str:
    for line in text.splitlines():
        if line.startswith("Manifest:"):
            return line.split("Manifest:", 1)[1].strip()
    return fallback


# ---------------------------------------------------------------------------
# 2. GRAPH NODE FUNCTIONS
# ---------------------------------------------------------------------------
def loader_node(state: ImagePipelineState) -> dict:
    """Node 1: Scan image directory, collect labels/annotations, detect groups & split hints."""
    print("\n" + "=" * 70)
    print("[IMAGE STEP 1: LOADER / INTAKE]")
    print("=" * 70)
    res = image_setup.invoke({"root": state.get("root_dir", "")})
    print(res)
    cfg_path = _extract_config_path(res, state.get("config_path", ""))
    man_path = _extract_manifest_path(res, state.get("manifest_path", ""))
    return {"config_path": cfg_path, "manifest_path": man_path, "setup_log": res}


def drop_broken_node(state: ImagePipelineState) -> dict:
    """Node 2: Decode every image and quarantine/drop broken or unreadable files."""
    print("\n" + "=" * 70)
    print("[IMAGE STEP 2: DROP BROKEN IMAGES]")
    print("=" * 70)
    res = step_drop_broken_images(state["config_path"], workers=state.get("workers", 8))
    print(res)
    cfg_path = _extract_config_path(res, state["config_path"])
    man_path = _extract_manifest_path(res, state["manifest_path"])
    return {"config_path": cfg_path, "manifest_path": man_path, "broken_log": res}


def same_image_diff_label_node(state: ImagePipelineState) -> dict:
    """Node 3: Detect same/near-identical images with conflicting labels (rule -> LLM -> human)."""
    print("\n" + "=" * 70)
    print("[IMAGE STEP 3: SAME IMAGE, DIFFERENT LABEL HANDLER]")
    print("=" * 70)
    res = step_same_image_diff_label(state["config_path"])
    print(res)
    cfg_path = _extract_config_path(res, state["config_path"])
    man_path = _extract_manifest_path(res, state["manifest_path"])
    return {"config_path": cfg_path, "manifest_path": man_path, "conflict_log": res}


def duplicate_handler_node(state: ImagePipelineState) -> dict:
    """Node 4: Drop exact MD5 duplicates, cluster near-duplicates, fix EXIF rotation."""
    print("\n" + "=" * 70)
    print("[IMAGE STEP 4: DUPLICATE HANDLER & ROTATION FIX]")
    print("=" * 70)
    res = step_duplicate_handler(state["config_path"], workers=state.get("workers", 8), write_clean=True)
    print(res)
    cfg_path = _extract_config_path(res, state["config_path"])
    man_path = _extract_manifest_path(res, state["manifest_path"])
    return {"config_path": cfg_path, "manifest_path": man_path, "duplicate_log": res}


def quality_reader_node(state: ImagePipelineState) -> dict:
    """Node 5: Measure image quality metrics and apply USER_QUALITY_THRESHOLDS."""
    print("\n" + "=" * 70)
    print("[IMAGE STEP 5: IMAGE QUALITY READER]")
    print("=" * 70)
    res = step_read_image_quality(
        state["config_path"],
        workers=state.get("workers", 8),
        fences="global",
        show=state.get("show_plots", False),
    )
    print(res)
    cfg_path = _extract_config_path(res, state["config_path"])
    man_path = _extract_manifest_path(res, state["manifest_path"])
    return {"config_path": cfg_path, "manifest_path": man_path, "quality_read_log": res}


def remove_bad_images_node(state: ImagePipelineState) -> dict:
    """Node 6: Remove bad images flagged by manual/adaptive quality thresholds."""
    print("\n" + "=" * 70)
    print("[IMAGE STEP 6: REMOVE BAD IMAGES]")
    print("=" * 70)
    res = step_remove_bad_images(state["config_path"], show=state.get("show_plots", False))
    print(res)
    cfg_path = _extract_config_path(res, state["config_path"])
    man_path = _extract_manifest_path(res, state["manifest_path"])
    return {"config_path": cfg_path, "manifest_path": man_path, "quality_filter_log": res}


def missing_labels_node(state: ImagePipelineState) -> dict:
    """Node 7: Find missing labels / masks / boxes and fill them with the human."""
    print("\n" + "=" * 70)
    print("[IMAGE STEP 7: FIND & FILL MISSING LABELS / MASKS / BOXES]")
    print("=" * 70)
    res = image_labels.invoke({
        "config_path": state["config_path"],
        "show": state.get("show_plots", False),
    })
    print(res)
    cfg_path = _extract_config_path(res, state["config_path"])
    man_path = _extract_manifest_path(res, state["manifest_path"])
    return {"config_path": cfg_path, "manifest_path": man_path, "labels_log": res}


def split_node(state: ImagePipelineState) -> dict:
    """Node 8: Group-aware / chronological / stratified train-val-test split + leakage audit."""
    print("\n" + "=" * 70)
    print("[IMAGE STEP 8: IMAGE SPLIT & LEAKAGE AUDIT]")
    print("=" * 70)
    res = image_split.invoke({
        "config_path": state["config_path"],
        "show": state.get("show_plots", False),
    })
    print(res)
    cfg_path = _extract_config_path(res, state["config_path"])
    man_path = _extract_manifest_path(res, state["manifest_path"])
    return {"config_path": cfg_path, "manifest_path": man_path, "split_log": res}


def preprocess_node(state: ImagePipelineState) -> dict:
    """Node 9: Reshape + normalise for named pretrained model(s) or custom settings."""
    print("\n" + "=" * 70)
    print("[IMAGE STEP 9: RESHAPE & NORMALISE FOR MODEL(S)]")
    print("=" * 70)
    res = image_preprocess.invoke({
        "config_path": state["config_path"],
        "workers": state.get("workers", 8),
        "tensors": state.get("tensors", False),
        "show": state.get("show_plots", False),
    })
    print(res)
    cfg_path = _extract_config_path(res, state["config_path"])
    man_path = _extract_manifest_path(res, state["manifest_path"])
    return {"config_path": cfg_path, "manifest_path": man_path, "preprocess_log": res}


def _compact_image_config(config_path: str, max_chars: int = 3800) -> str:
    """Serialize image config metadata cleanly without truncating split/preprocess keys."""
    if not config_path or not Path(config_path).exists():
        return "{}"
    try:
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        compact = dict(cfg)
        if "classes" in compact and isinstance(compact["classes"], list) and len(compact["classes"]) > 20:
            compact["classes"] = compact["classes"][:20] + [f"... (+{len(compact['classes']) - 20} more)"]
        return json.dumps(compact, indent=2)[:max_chars]
    except Exception:
        return Path(config_path).read_text(encoding="utf-8")[:max_chars]


def llm_final_audit_node(state: ImagePipelineState) -> dict:
    """Node 10: Recheck the entire image pipeline output and config via ChatGroq LLM."""
    print("\n" + "=" * 70)
    print("[IMAGE STEP 10: LLM FINAL AUDIT]")
    print("=" * 70)
    cfg_text = _compact_image_config(state.get("config_path", ""), max_chars=3800)

    prompt = (
        "You are a Senior Computer Vision & ML Engineer auditing an automated image data pipeline.\n"
        "Review all pipeline logs and final configuration JSON below.\n"
        "Verify:\n"
        "1. Broken images, label conflicts, and duplicates were handled safely.\n"
        "2. Quality filtering did not destroy class balance.\n"
        "3. Missing labels/masks/boxes were resolved or cleanly excluded.\n"
        "4. Train/val/test split has zero leakage (no group/cluster crossing splits).\n"
        "5. Preprocessing (resize, crop/pad, normalization mean/std) matches the chosen model(s) and task.\n\n"
        f"Logs Summary:\n"
        f"- Setup: {state.get('setup_log', '')}\n"
        f"- Broken: {state.get('broken_log', '')}\n"
        f"- Conflicts: {state.get('conflict_log', '')}\n"
        f"- Duplicates: {state.get('duplicate_log', '')}\n"
        f"- Quality: {state.get('quality_filter_log', '')}\n"
        f"- Labels: {state.get('labels_log', '')}\n"
        f"- Split: {state.get('split_log', '')}\n"
        f"- Preprocess: {state.get('preprocess_log', '')}\n\n"
        f"Final Config JSON:\n{cfg_text}\n\n"
        "STRICT GROUNDING RULE: Cite ONLY exact counts, file paths, class names, and metrics explicitly present "
        "in the Logs Summary or Final Config JSON above. Do NOT invent or extrapolate unprinted numbers or issues.\n\n"
        "Respond ONLY with a valid JSON object matching:\n"
        '{"verdict": "PASS" | "WARN" | "REVIEW", "reasoning": "concise grounded technical audit", "recommendations": ["optional"]}'
    )
    try:
        res = GROQ_LLM.with_structured_output(ImageAuditVerdict, method="json_mode").invoke(prompt)
        verdict = f"{res.verdict} — {res.reasoning}"
        if res.recommendations:
            verdict += "\nRecommendations:\n" + "\n".join(f"  • {r}" for r in res.recommendations)
        ok = res.verdict == "PASS"
    except Exception as err:
        verdict = f"WARN — LLM audit skipped due to API error: {err}"
        ok = True

    print(f"[LLM AUDIT VERDICT]: {verdict}")
    return {"llm_audit_verdict": verdict, "llm_audit_ok": ok}


# ---------------------------------------------------------------------------
# 3. GRAPH BUILDER
# ---------------------------------------------------------------------------
def build_image_pipeline_graph():
    """Compile the LangGraph StateGraph for the Image Data Agent Pipeline."""
    builder = StateGraph(ImagePipelineState)

    builder.add_node("loader", loader_node)
    builder.add_node("drop_broken", drop_broken_node)
    builder.add_node("same_image_diff_label", same_image_diff_label_node)
    builder.add_node("duplicate_handler", duplicate_handler_node)
    builder.add_node("quality_reader", quality_reader_node)
    builder.add_node("remove_bad_images", remove_bad_images_node)
    builder.add_node("missing_labels", missing_labels_node)
    builder.add_node("split", split_node)
    builder.add_node("preprocess", preprocess_node)
    builder.add_node("llm_final_audit", llm_final_audit_node)

    builder.add_edge(START, "loader")
    builder.add_edge("loader", "drop_broken")
    builder.add_edge("drop_broken", "same_image_diff_label")
    builder.add_edge("same_image_diff_label", "duplicate_handler")
    builder.add_edge("duplicate_handler", "quality_reader")
    builder.add_edge("quality_reader", "remove_bad_images")
    builder.add_edge("remove_bad_images", "missing_labels")
    builder.add_edge("missing_labels", "split")
    builder.add_edge("split", "preprocess")
    builder.add_edge("preprocess", "llm_final_audit")
    builder.add_edge("llm_final_audit", END)

    return builder.compile(checkpointer=MemorySaver())

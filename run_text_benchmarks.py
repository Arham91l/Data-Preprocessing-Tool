"""
=============================================================================
TEXT PIPELINE BENCHMARK RUNNER (run_text_benchmarks.py)
=============================================================================
Executes the full LangGraph Text Data Agent Pipeline (with per-step ChatGroq
LLM verification) across 3 diverse real-world text datasets:
  1. UCI SMS Spam Collection (Classification + Classic TF-IDF)
  2. IMDB Movie Reviews (Classification + Transformer)
  3. GoEmotions Multi-Label (Multi-Label + Classic TF-IDF)
=============================================================================
"""

import sys
import time
import builtins
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src_text.text_pipeline_graph import build_text_pipeline_graph


def make_smart_input(task_code: str, family_code: str, tokenizer_name: str, desc: str):
    """Return a prompt-aware input() replacement for unattended end-to-end testing."""
    seen = {}
    def smart_input(prompt: str = "") -> str:
        seen[prompt] = seen.get(prompt, 0) + 1
        if seen[prompt] > 3:
            raise RuntimeError(f"Repeated prompt detected (>3 times): {prompt}")
        p = prompt.lower()
        if "task?" in p:
            ans = task_code
        elif "multi-label format?" in p:
            ans = "d"
        elif "delimiter" in p or "separator" in p:
            ans = "|"
        elif "column holding the labels" in p or "column with the labels" in p or "label column" in p:
            ans = "labels" if task_code == "m" else ""
        elif "model family?" in p:
            ans = family_code
        elif "tokenizer or model name" in p:
            ans = tokenizer_name
        elif "language(s) of the texts" in p:
            ans = "en"
        elif "validation share" in p or "test share" in p:
            ans = "15"
        elif "personal data" in p or "sensitive content" in p:
            ans = "n"
        elif "cloud llm see sample texts" in p:
            ans = "y"
        elif "one line describing" in p:
            ans = desc
        elif "cleaning steps:" in p:
            ans = "a"
        elif "empty or unreadable texts:" in p:
            ans = "d"
        elif "same text, different labels" in p or "near-duplicates:" in p:
            ans = "t" if "near-duplicates:" in p else "m"
        elif "bad texts:" in p:
            ans = "d"
        elif "uneven loss:" in p or "continue with the removal" in p:
            ans = "y"
        elif "missing labels:" in p:
            ans = "d"
        elif "split shares" in p:
            ans = ""
        elif "classic ml vectorizer" in p:
            ans = "t"
        elif "max vocabulary features" in p or "max sequence length" in p:
            ans = ""
        elif "same author" in p or "ordered in time" in p or "grouped" in p or "belong together" in p:
            ans = "n"
        elif "enter =" in p or "allow_blank" in p or "press enter" in p:
            ans = ""
        elif "(y/n)" in p:
            ans = "n"
        else:
            ans = ""
        print(f"{prompt} [AUTO -> {ans!r}]")
        return ans
    return smart_input


BENCHMARKS = [
    {
        "name": "UCI SMS Spam Collection",
        "path": "data_text/sms_spam.csv",
        "task": "c",
        "family": "l",
        "tokenizer": "",
        "desc": "SMS messages labeled ham or spam",
    },
    {
        "name": "IMDB Movie Reviews",
        "path": "data_text/imdb_sample.csv",
        "task": "c",
        "family": "t",
        "tokenizer": "distilbert-base-uncased",
        "desc": "Movie reviews labeled positive or negative",
    },
    {
        "name": "GoEmotions Multi-Label",
        "path": "data_text/go_emotions_multilabel.csv",
        "task": "m",
        "family": "l",
        "tokenizer": "",
        "desc": "Reddit comments with multiple emotion labels",
    },
]


def main():
    graph = build_text_pipeline_graph()
    orig_input = builtins.input
    results = []

    for i, bm in enumerate(BENCHMARKS, 1):
        print("\n" + "#" * 75)
        print(f"# [{i}/3] RUNNING TEXT BENCHMARK: {bm['name']} ({bm['path']})")
        print("#" * 75)
        t0 = time.time()
        builtins.input = make_smart_input(bm["task"], bm["family"], bm["tokenizer"], bm["desc"])

        initial_state = {
            "source_path": bm["path"],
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
        try:
            out = graph.invoke(initial_state, config={"configurable": {"thread_id": f"text_bm_{i}"}})
            dur = round(time.time() - t0, 1)
            man_path = out.get("manifest_path", "")
            df_out = pd.read_csv(man_path) if man_path and Path(man_path).exists() else pd.DataFrame()
            verdicts = out.get("step_verdicts", {})
            n_pass = sum(1 for v in verdicts.values() if v.startswith("PASS"))
            results.append({
                "Benchmark": bm["name"],
                "Task": bm["task"],
                "Model": bm["family"],
                "Status": "PASS",
                "Duration_s": dur,
                "Final_Rows": len(df_out),
                "Splits": df_out["split"].value_counts().to_dict() if "split" in df_out.columns else {},
                "Step_LLM_Pass": f"{n_pass}/{len(verdicts)}",
                "Final_LLM_Audit": out.get("llm_audit_verdict", "").split("—")[0].strip(),
            })
        except Exception as err:
            dur = round(time.time() - t0, 1)
            print(f"[!] BENCHMARK FAILED: {err}")
            results.append({
                "Benchmark": bm["name"],
                "Task": bm["task"],
                "Model": bm["family"],
                "Status": f"FAIL: {err}",
                "Duration_s": dur,
                "Final_Rows": 0,
                "Splits": {},
                "Step_LLM_Pass": "0/0",
                "Final_LLM_Audit": "FAIL",
            })
        finally:
            builtins.input = orig_input

    res_df = pd.DataFrame(results)
    print("\n" + "=" * 75)
    print("TEXT BENCHMARK SUMMARY (3 DATASETS)")
    print("=" * 75)
    print(res_df.to_string(index=False))
    res_df.to_csv("outputs/text/text_benchmarks_summary.csv", index=False)


if __name__ == "__main__":
    main()

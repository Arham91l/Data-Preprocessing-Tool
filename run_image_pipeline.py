"""
=============================================================================
RUNNER: IMAGE DATA AGENT PIPELINE CLI (run_image_pipeline.py)
=============================================================================
PURPOSE:
  Main entry point to execute the full LangGraph Image Data Agent Pipeline.

USAGE:
  python run_image_pipeline.py --data path/to/images_folder
  python run_image_pipeline.py --data path/to/images_folder --workers 8 --tensors
  python run_image_pipeline.py --data path/to/images_folder --auto
=============================================================================
"""

import sys
import argparse
from pathlib import Path

# Ensure root workspace is in sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src_image.image_config import set_autonomous_mode
from src_image.image_pipeline_graph import build_image_pipeline_graph


def main():
    parser = argparse.ArgumentParser(description="Autonomous Image Data Agent Pipeline")
    parser.add_argument("--data", type=str, default="", help="Path to root folder containing images")
    parser.add_argument("--session", type=str, default="image_session_01", help="Thread ID for state checkpoints")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel image worker threads")
    parser.add_argument("--tensors", action="store_true", help="Also export normalized float32 .npy tensors")
    parser.add_argument("--show", action="store_true", help="Display matplotlib windows interactively")
    parser.add_argument("--auto", action="store_true", help="Run autonomously using recommended defaults")
    args = parser.parse_args()

    if args.auto:
        set_autonomous_mode(True)
        print("\n[MODE] Running Image Pipeline in AUTONOMOUS mode")

    print(f"\nInitializing Image Data Agent Pipeline for: {args.data or '(interactive prompt)'}")
    graph = build_image_pipeline_graph()

    initial_state = {
        "root_dir": args.data,
        "config_path": "",
        "manifest_path": "",
        "workers": args.workers,
        "tensors": args.tensors,
        "show_plots": args.show,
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

    config = {"configurable": {"thread_id": args.session}}
    final_state = graph.invoke(initial_state, config=config)

    print("\n" + "=" * 70)
    print("[SUCCESS] Image Pipeline execution finished.")
    print("=" * 70)
    print(f"Final Manifest: {final_state.get('manifest_path')}")
    print(f"Final Config:   {final_state.get('config_path')}")
    print(f"LLM Audit:      {final_state.get('llm_audit_verdict')}")


if __name__ == "__main__":
    main()

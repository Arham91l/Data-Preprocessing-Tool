"""
=============================================================================
RUNNER: DATA AGENT PIPELINE CLI (run_pipeline.py)
=============================================================================
PURPOSE:
  Main entry point to execute the full LangGraph data cleaning & engineering pipeline.

USAGE:
  python run_pipeline.py --data cardio_train.csv --target cardio
  python run_pipeline.py --data data/titanic.csv --target survived
=============================================================================
"""

import sys
import argparse
from pathlib import Path

# Ensure root workspace is in sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src_tabular.pipeline_graph import build_pipeline_graph


def main():
    parser = argparse.ArgumentParser(description="Autonomous Tabular Data Agent Pipeline")
    parser.add_argument("--data", type=str, default="Diabetes.csv", help="Path to raw CSV dataset")
    parser.add_argument("--target", type=str, default="", help="Target column name (optional)")
    parser.add_argument("--session", type=str, default="session_01", help="Thread ID for state checkpoints")
    args = parser.parse_args()

    print(f"\nInitializing Data Agent Pipeline for: {args.data}")
    graph = build_pipeline_graph()

    initial_state = {
        "dataset_path": args.data,
        "target_col": args.target,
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
        "final_test_path": ""
    }

    config = {"configurable": {"thread_id": args.session}}
    final_output = graph.invoke(initial_state, config=config)

    print("\n[SUCCESS] Pipeline execution finished.")
    print(f"Final Train Set: {final_output.get('final_train_path')}")
    print(f"Final Test Set:  {final_output.get('final_test_path')}")


if __name__ == "__main__":
    main()

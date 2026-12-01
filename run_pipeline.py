"""CLI runner. Pauses at each STTM gate for approval (or use --auto-approve).

    python run_pipeline.py --auto-approve
    python run_pipeline.py --intent "Which region sells the most?"
"""
import argparse
import sys
from pathlib import Path

from agents.orchestrator import run_next, start_pipeline
from core.config import SAMPLE_DIR, llm_provider


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(SAMPLE_DIR), help="folder with the raw CSVs")
    ap.add_argument("--intent", default="", help="business question")
    ap.add_argument("--auto-approve", action="store_true", help="approve every STTM without prompting")
    ap.add_argument("--sample-rows", type=int, default=0, help="use only the first N rows of each CSV (e.g. 10 for LLM tests)")
    a = ap.parse_args()

    files = sorted(Path(a.data).glob("*.csv"))
    if a.sample_rows:  # program guideline: start LLM testing with ~10 records per table
        import pandas as pd
        from core.config import DATA
        small = DATA / "sample_small"
        small.mkdir(exist_ok=True)
        for i, f in enumerate(files):
            p = small / f.name
            pd.read_csv(f, dtype=str).head(a.sample_rows).to_csv(p, index=False)
            files[i] = p
    print(f"LLM provider: {llm_provider()}  |  files: {[f.name for f in files]}")
    state = start_pipeline(files, a.intent)
    print(f"run_id = {state.run_id}")
    while state.status not in ("complete", "failed"):
        state = run_next(state)
        print(f"  -> status: {state.status}")
        if state.status == "failed":
            print("FAILED:", state.error)
            sys.exit(1)
        gate = {"awaiting_bronze_approval": state.sttm_bronze_path, "awaiting_silver_approval": state.sttm_silver_path,
                "awaiting_gold_approval": state.sttm_gold_path}.get(state.status)
        if gate:
            print(f"     STTM to review: {gate}")
            if not a.auto_approve and input("     Approve? [y/N] ").strip().lower() != "y":
                print("Stopped: STTM not approved."); return
    print("Report:", state.report_path)


if __name__ == "__main__":
    main()

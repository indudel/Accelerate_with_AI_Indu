"""Agent 3 - Bronze Agent: ingests raw CSV -> Parquet exactly as received (plus lineage columns)."""
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from langchain_core.tools import tool

from agents.base import guard, run_agent
from core.config import layer_dir


def make_bronze_tools(files, sttm_bronze_path, run_id, scratchpad):
    @tool
    @guard
    def inspect_task_tool(task_description: str) -> str:
        """Preview each CSV and list all Bronze STTM transformation rules. Call this FIRST to form the ingestion plan."""
        sttm = pd.read_csv(sttm_bronze_path)
        out = {}
        for f in files:
            df = pd.read_csv(f, dtype=str, nrows=3)
            out[Path(f).stem] = {"columns": list(df.columns), "sample": df.head(2).to_dict("records")}
        return json.dumps({"files": out, "sttm_rules": len(sttm),
                           "rules_preview": sttm.head(8).to_dict("records")}, indent=1, default=str)

    @tool
    @guard
    def bronze_ingestion_tool(task_description: str) -> str:
        """Execute the approved Bronze STTM: read every raw CSV as strings, apply mappings, add lineage metadata, write *_bronze.parquet."""
        sttm = pd.read_csv(sttm_bronze_path).fillna("")
        out_dir, paths, report = layer_dir("bronze", run_id), [], {}
        for f in files:
            table = Path(f).stem
            rules = sttm[sttm.source_table == table]
            if rules.empty:
                raise ValueError(f"No Bronze STTM rules for table '{table}'")
            raw = pd.read_csv(f, dtype=str)
            out = pd.DataFrame(index=raw.index)
            for _, r in rules.iterrows():
                logic = r.transformation_logic
                if logic == "copy_as_string":
                    out[r.target_col] = raw[r.source_col]
                elif logic == "metadata:run_id":
                    out[r.target_col] = run_id
                elif logic == "metadata:source_file":
                    out[r.target_col] = Path(f).name
                elif logic == "metadata:ingested_at":
                    out[r.target_col] = datetime.now().isoformat(timespec="seconds")
            p = out_dir / f"{table}_bronze.parquet"
            out.to_parquet(p, index=False)
            paths.append(str(p))
            report[table] = len(out)
        scratchpad["bronze_output_paths"] = paths
        return f"Bronze ingestion complete. Rows per table: {report}. Files: {paths}"

    return [inspect_task_tool, bronze_ingestion_tool]


def run_bronze_agent(llm, run_id, files, sttm_bronze_path, scratchpad, task_description):
    tools = make_bronze_tools(files, sttm_bronze_path, run_id, scratchpad)
    args = {"task_description": task_description}
    return run_agent("bronze", llm, tools, "Bronze Agent (raw CSV -> Parquet ingestion)", task_description, run_id,
                     {"files": [str(f) for f in files], "sttm": sttm_bronze_path},
                     scratchpad, ["bronze_output_paths"], [(tools[0], args), (tools[1], args)])

"""Agent 4 - Silver Agent: cleanses Bronze data by executing the approved Silver STTM."""
import json
from pathlib import Path

import pandas as pd
from langchain_core.tools import tool

from agents.base import guard, run_agent
from core.config import layer_dir
from core.transforms import canonicalize_series, standardize_date


def cleanse_table(df: pd.DataFrame, rules: pd.DataFrame, table: str):
    """Apply STTM rules to one Bronze table. Returns (clean_df, stats)."""
    d = df.drop(columns=[c for c in df.columns if c.startswith("_")]).copy()
    stats = {"rows_in": len(d)}
    for c in d.columns:  # strip whitespace, blank -> null
        d[c] = d[c].astype("object").map(lambda v: v.strip() or None if isinstance(v, str) else v)
    col_rules = rules[rules.source_col != "*"]

    def logic_rows(prefix):
        return col_rules[col_rules.transformation_logic.str.startswith(prefix)]

    # 1. normalise values
    for _, r in logic_rows("standardize_date").iterrows():
        d[r.target_col] = standardize_date(d[r.source_col])
    for _, r in logic_rows("canonicalize:").iterrows():
        canon = r.transformation_logic.split(":", 1)[1].split("|")
        before = d[r.source_col].nunique()
        d[r.target_col] = canonicalize_series(d[r.source_col], canon)
        stats[f"{r.target_col}_variants_merged"] = int(before - d[r.target_col].nunique())
    for _, r in logic_rows("cast_").iterrows():
        n = pd.to_numeric(d[r.source_col], errors="coerce")
        d[r.target_col] = n.astype("Int64") if r.transformation_logic == "cast_int" else n.astype(float)
    # 2. nulls
    for _, r in logic_rows("drop_if_null").iterrows():
        n = len(d)
        d = d[d[r.source_col].notna()]
        stats[f"rows_dropped_null_{r.source_col}"] = n - len(d)
    for _, r in logic_rows("fill:").iterrows():
        stats[f"{r.source_col}_filled"] = int(d[r.source_col].isna().sum())
        d[r.target_col] = d[r.source_col].fillna(r.transformation_logic.split(":", 1)[1])
    for _, r in logic_rows("fill_").iterrows():
        how, c = r.transformation_logic, r.source_col
        if d[c].isna().any():
            d[c] = d[c].fillna({"fill_median": lambda s: s.median(), "fill_mean": lambda s: s.mean(),
                                "fill_mode": lambda s: s.mode().iloc[0]}[how](d[c].dropna()))
    # 3. de-duplicate on business key (after normalisation so format variants collapse)
    for _, r in rules[rules.transformation_logic.str.startswith("drop_duplicates:")].iterrows():
        n = len(d)
        d = d.drop_duplicates(subset=[r.transformation_logic.split(":", 1)[1]], keep="first")
        stats["duplicates_removed"] = n - len(d)
    d = d.reset_index(drop=True)
    # 4. recompute / derive
    for _, r in logic_rows("recompute:").iterrows():
        expr = r.transformation_logic.split(":", 1)[1]
        a, b = expr.split("*")
        new = (d[a].astype(float) * d[b].astype(float)).round(2)
        stats[f"{r.target_col}_corrected"] = int(((new - d[r.target_col].astype(float)).abs() > 0.01).sum())
        d[r.target_col] = new
    for _, r in logic_rows("derive_transaction_type").iterrows():
        d[r.target_col] = (d[r.source_col] < 0).map({True: "Return", False: "Sale"})
    for _, r in logic_rows("flag_outlier:").iterrows():
        price, grp = r.transformation_logic.split(":", 1)[1].split("|")
        ratio = d[price] / d.groupby(grp)[price].transform("median")
        d[r.target_col] = (ratio < 0.5) | (ratio > 2)
        stats["price_anomalies_flagged"] = int(d[r.target_col].sum())
    # 5. keep approved columns only, inject surrogate key as column 0
    approved = list(dict.fromkeys(rules.target_col))
    d = d[[c for c in approved if c in d.columns]]
    d.insert(0, f"pk_{table}_silver_id", range(1, len(d) + 1))
    stats["rows_out"] = len(d)
    return d, stats


def make_silver_tools(bronze_paths, sttm_silver_path, run_id, scratchpad):
    @tool
    @guard
    def inspect_task_tool(task_description: str) -> str:
        """Preview Bronze Parquet schemas (columns, null counts, samples) and list the STTM cleansing rules per column. Call FIRST."""
        sttm = pd.read_csv(sttm_silver_path).fillna("")
        out = {}
        for p in bronze_paths:
            df = pd.read_parquet(p)
            t = Path(p).stem.removesuffix("_bronze")
            out[t] = {"rows": len(df), "nulls": {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()},
                      "rules": sttm[sttm.source_table == t][["source_col", "transformation_logic"]].values.tolist()}
        return json.dumps(out, indent=1, default=str)

    @tool
    @guard
    def silver_ingestion_tool(task_description: str) -> str:
        """Execute the approved Silver STTM: cleanse every Bronze table (nulls, dedupe, casts, dates, text normalisation) and write *_silver.parquet."""
        sttm = pd.read_csv(sttm_silver_path).fillna("")
        out_dir, paths, all_stats = layer_dir("silver", run_id), [], {}
        for p in bronze_paths:
            t = Path(p).stem.removesuffix("_bronze")
            rules = sttm[sttm.source_table == t]
            clean, stats = cleanse_table(pd.read_parquet(p), rules, t)
            out = out_dir / f"{t}_silver.parquet"
            clean.to_parquet(out, index=False)
            paths.append(str(out))
            all_stats[t] = stats
        scratchpad["silver_output_paths"] = paths
        scratchpad["silver_stats"] = all_stats
        return f"Silver cleansing complete. Stats: {json.dumps(all_stats)}"

    return [inspect_task_tool, silver_ingestion_tool]


def run_silver_agent(llm, run_id, bronze_paths, sttm_silver_path, scratchpad, task_description):
    tools = make_silver_tools(bronze_paths, sttm_silver_path, run_id, scratchpad)
    args = {"task_description": task_description}
    return run_agent("silver", llm, tools, "Silver Agent (cleanses Bronze data)", task_description, run_id,
                     {"bronze": bronze_paths, "sttm": sttm_silver_path},
                     scratchpad, ["silver_output_paths"], [(tools[0], args), (tools[1], args)])

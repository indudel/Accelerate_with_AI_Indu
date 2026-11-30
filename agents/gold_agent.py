"""Agent 5 - Gold Agent: materialises analytics tables by executing the approved Gold STTM."""
import json
from pathlib import Path

import pandas as pd
from langchain_core.tools import tool

from agents.base import guard, run_agent
from core.config import layer_dir

AGG = {"sum": "sum", "avg": "mean", "count": "count", "max": "max", "min": "min"}


def materialise(silver_paths, sttm: pd.DataFrame):
    tables = {Path(p).stem.removesuffix("_silver"): pd.read_parquet(p) for p in silver_paths}
    star = sttm[sttm.target_table == "*"]
    fact = None
    for _, r in star[star.transformation_logic.str.startswith("join:")].iterrows():
        spec, opts = r.transformation_logic[5:].split("|")
        (lt, lk), (rt, rk) = (s.rsplit(".", 1) for s in spec.split("="))
        lt, rt = lt.removesuffix("_silver"), rt.removesuffix("_silver")
        if fact is None:
            fact = tables[lt].copy()
        right = tables[rt]
        right = right[[c for c in right.columns if c == rk or (c not in fact.columns and not c.startswith("pk_"))]]
        fact = fact.merge(right, left_on=lk, right_on=rk, how=opts.split("=")[1])  # outer join on *_id columns
    if fact is None:
        fact = next(iter(tables.values())).copy()
    for _, r in star[star.transformation_logic.str.startswith("filter:")].iterrows():
        col, val = r.transformation_logic[7:].split("=")
        fact = fact[fact[col].fillna(False).astype(bool) == (val == "True")]  # keep rows whose flag equals the value
    for _, r in star[star.transformation_logic.str.startswith("derive:")].iterrows():
        kind = r.transformation_logic[7:]
        if kind == "sale_month":
            fact["sale_month"] = pd.to_datetime(fact[r.source_col]).dt.strftime("%Y-%m")
        elif kind == "gross_sales":
            fact["gross_sales"] = fact[r.source_col].where(fact.get("transaction_type", "Sale") != "Return", 0.0)
        elif kind == "return_amount":
            fact["return_amount"] = fact[r.source_col].where(fact.get("transaction_type", "Sale") == "Return", 0.0)
    out = {}
    for target, rules in sttm[sttm.target_table != "*"].groupby("target_table", sort=False):
        groups = rules[rules.transformation_logic == "group_by"]
        aggs = rules[rules.transformation_logic.isin(AGG)]
        keys = groups.source_col.tolist()
        f = fact.copy()
        f[keys] = f[keys].fillna("Unknown")  # e.g. transactions whose store_id was missing
        named = {r.target_col: (r.source_col, AGG[r.transformation_logic]) for _, r in aggs.iterrows()}
        df = f.groupby(keys, dropna=False).agg(**named).reset_index()
        df = df.rename(columns=dict(zip(groups.source_col, groups.target_col)))
        df = df.round(2).sort_values(df.columns[len(keys)], ascending=False).reset_index(drop=True)
        if target == "monthly_sales_trend":
            df = df.sort_values("sale_month").reset_index(drop=True)
        df.insert(0, "pk_gold_id", range(1, len(df) + 1))
        out[target] = df
    return out


def make_gold_tools(silver_paths, sttm_gold_path, business_intent, run_id, scratchpad):
    @tool
    @guard
    def inspect_task_tool(task_description: str) -> str:
        """Preview Silver schemas AND the Gold STTM rules (joins, filters, aggregations). Call FIRST to form the plan."""
        sttm = pd.read_csv(sttm_gold_path).fillna("")
        silver = {Path(p).stem: {"rows": len(pd.read_parquet(p)), "columns": list(pd.read_parquet(p).columns)}
                  for p in silver_paths}
        return json.dumps({"business_intent": business_intent, "silver": silver,
                           "target_tables": sorted(sttm[sttm.target_table != "*"].target_table.unique()),
                           "join_filter_derive_rules": sttm[sttm.target_table == "*"].transformation_logic.tolist()}, indent=1)

    @tool
    @guard
    def gold_ingestion_tool(task_description: str) -> str:
        """Materialise Gold: join Silver tables (outer join on _id columns), filter anomalies, groupby().agg() and write one Parquet per target table."""
        sttm = pd.read_csv(sttm_gold_path).fillna("")
        tables = materialise(silver_paths, sttm)
        out_dir, paths = layer_dir("gold", run_id), []
        for name, df in tables.items():
            p = out_dir / f"{name}.parquet"
            df.to_parquet(p, index=False)
            paths.append(str(p))
        scratchpad["gold_output_paths"] = paths
        return f"Gold materialised: { {n: len(d) for n, d in tables.items()} }. Files: {paths}"

    return [inspect_task_tool, gold_ingestion_tool]


def run_gold_agent(llm, run_id, silver_paths, sttm_gold_path, business_intent, scratchpad, task_description):
    tools = make_gold_tools(silver_paths, sttm_gold_path, business_intent, run_id, scratchpad)
    args = {"task_description": task_description}
    return run_agent("gold", llm, tools, "Gold Agent (materialises analytics tables)", task_description, run_id,
                     {"silver": silver_paths, "sttm": sttm_gold_path, "business_intent": business_intent},
                     scratchpad, ["gold_output_paths"], [(tools[0], args), (tools[1], args)])

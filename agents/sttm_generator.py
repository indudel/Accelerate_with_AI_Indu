"""Agent 2 - STTM Agent (unified): writes the Source-to-Target Mapping for the Bronze, Silver or Gold layer.

Each STTM is a CSV a human reviews and approves before the next phase executes it.
"""
import json
import re
from pathlib import Path

import pandas as pd
from langchain_core.tools import tool

from agents.base import guard, run_agent
from core.config import DIRS
from core.transforms import cluster_variants, infer_column_type

STTM_COLS = ["source_table", "source_col", "target_table", "target_col", "target_dtype", "transformation_logic"]


def snake(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", name.strip().lower()).strip("_")


def _stem(path, suffix) -> str:
    s = Path(path).stem
    return s[: -len(suffix)] if s.endswith(suffix) else s


# ---------------------------------------------------------------- Bronze STTM
def build_bronze_sttm(profile: dict) -> pd.DataFrame:
    rows = []
    for table, t in profile["tables"].items():
        for col in t["columns"]:
            rows.append([table, col, f"{table}_bronze", snake(col), "string", "copy_as_string"])
        for meta in ("_run_id", "_source_file", "_ingested_at"):
            rows.append([table, "", f"{table}_bronze", meta, "string", f"metadata:{meta.strip('_')}"])
    return pd.DataFrame(rows, columns=STTM_COLS)


# ---------------------------------------------------------------- Silver STTM
def build_silver_sttm(bronze_paths) -> pd.DataFrame:
    frames = {_stem(p, "_bronze"): pd.read_parquet(p) for p in bronze_paths}
    meta = {"_run_id", "_source_file", "_ingested_at"}
    types = {t: {c: infer_column_type(df[c], c) for c in df.columns if c not in meta} for t, df in frames.items()}
    # reference vocabularies: a categorical column that also exists in another table (e.g. products.category)
    ref = {}
    for t, df in frames.items():
        for c, ty in types[t].items():
            if ty == "categorical" and df[c].nunique() <= 8 and c not in ref:
                ref[c] = sorted(df[c].dropna().str.strip().unique())
    rows = []
    for t, df in frames.items():
        tt = f"{t}_silver"
        key = next((c for c in df.columns if c.endswith("_id")), None)
        has_q = {"quantity", "unit_price", "total_amount"} <= set(df.columns)

        def add(src, tgt, dtype, logic):
            rows.append([t, src, tt, tgt, dtype, logic])

        for c, ty in types[t].items():
            nulls = df[c].isna().sum() + (df[c].astype(str).str.strip() == "").sum()
            if ty == "id":
                add(c, c, "string", "strip")
                if c == key:
                    add(c, c, "string", "drop_if_null")
                elif nulls:
                    add(c, c, "string", "fill:UNKNOWN")
            elif ty == "date":
                add(c, c, "datetime", "standardize_date")
                if nulls:
                    add(c, c, "datetime", "drop_if_null")
            elif ty in ("integer", "float"):
                add(c, c, "int" if ty == "integer" else "float", "cast_int" if ty == "integer" else "cast_float")
                if nulls:
                    add(c, c, ty, "fill_median")
            else:  # categorical / text
                canon = None
                if ty == "categorical":
                    raw = df[c].dropna().astype(str).str.strip()
                    canon = ref.get(c) if (c in ref and set(raw) - set(ref[c])) else None
                    if canon is None:
                        cl = cluster_variants(raw)
                        canon = cl if len(cl) < raw.nunique() else None
                add(c, c, "string", f"canonicalize:{'|'.join(canon)}" if canon else "strip")
                if ty == "categorical" and nulls:
                    add(c, c, "string", "fill_mode")
        if key:
            add("*", key, "string", f"drop_duplicates:{key}")
        if has_q:
            add("quantity", "total_amount", "float", "recompute:quantity*unit_price")
            if (pd.to_numeric(df["quantity"], errors="coerce") < 0).any():
                add("quantity", "transaction_type", "string", "derive_transaction_type:quantity")
            if "product_id" in df.columns:
                add("unit_price", "is_price_anomaly", "bool", "flag_outlier:unit_price|product_id")
    return pd.DataFrame(rows, columns=STTM_COLS)


# ---------------------------------------------------------------- Gold STTM
GOLD_COLS = ["target_table", "target_col", "source_table", "source_col", "transformation_logic"]


def build_gold_sttm(silver_paths) -> pd.DataFrame:
    frames = {_stem(p, "_silver"): pd.read_parquet(p) for p in silver_paths}
    fact_name = next((t for t, df in frames.items() if {"quantity", "total_amount"} <= set(df.columns)), None)
    if fact_name is None:
        raise ValueError("No fact table with quantity and total_amount found in Silver layer")
    fact = f"{fact_name}_silver"
    rows = []

    def add(*r):
        rows.append(list(r))

    # join rules: fact -> every dimension sharing an *_id column
    dims_cols = set(frames[fact_name].columns)
    for t, df in frames.items():
        if t == fact_name:
            continue
        shared = [c for c in df.columns if c.endswith("_id") and not c.startswith("pk_") and c in frames[fact_name].columns]
        if shared:
            add("*", "", f"{t}_silver", shared[0], f"join:{fact}.{shared[0]}={t}_silver.{shared[0]}|how=outer")
            dims_cols |= set(df.columns)
    if "is_price_anomaly" in dims_cols:
        add("*", "is_price_anomaly", fact, "is_price_anomaly", "filter:is_price_anomaly=False")
    add("*", "sale_month", fact, "transaction_date", "derive:sale_month")
    add("*", "gross_sales", fact, "total_amount", "derive:gross_sales")
    add("*", "return_amount", fact, "total_amount", "derive:return_amount")

    measures = [("net_revenue", "total_amount", "sum"), ("gross_sales", "gross_sales", "sum"),
                ("returns_amount", "return_amount", "sum"), ("units_sold", "quantity", "sum"),
                ("transactions", "transaction_id", "count"), ("avg_unit_price", "unit_price", "avg")]
    dims = [("sales_by_category", ["category"]), ("sales_by_region", ["region"]),
            ("sales_by_store", ["store_name", "region"]), ("monthly_sales_trend", ["sale_month"]),
            ("product_performance", ["product_name", "category"])]
    available = dims_cols | {"sale_month"}
    for target, groups in dims:
        if not set(groups) <= available:
            continue
        for g in groups:
            add(target, g, fact, g, "group_by")
        for tc, sc, agg in measures:
            add(target, tc, fact, sc, agg)
    return pd.DataFrame(rows, columns=GOLD_COLS)


# ---------------------------------------------------------------- tools
def make_sttm_tools(run_id, business_intent, profile_path, bronze_paths, silver_paths, scratchpad, layer):
    """Tool factory for the STTM agent; context paths are baked in via closure."""

    def _save(df, name):
        path = DIRS["sttm"] / f"sttm_{name}_{run_id[:8]}.csv"
        df.to_csv(path, index=False)
        scratchpad[f"sttm_{name}_path"] = str(path)
        return path

    @tool
    @guard
    def inspect_context_tool(task_description: str) -> str:
        """Preview the source context for the requested layer (profile for Bronze, Bronze schemas for Silver, Silver schemas for Gold)."""
        if layer == "bronze":
            p = json.loads(Path(profile_path).read_text(encoding="utf-8"))
            return json.dumps({"business_intent": business_intent, "join_keys": p["join_keys"],
                               "quality_notes": p["quality_notes"],
                               "tables": {t: list(v["columns"]) for t, v in p["tables"].items()}}, indent=1)
        paths = bronze_paths if layer == "silver" else silver_paths
        out = {}
        for pth in paths:
            df = pd.read_parquet(pth)
            out[Path(pth).stem] = {"rows": len(df), "columns": list(df.columns)}
        return json.dumps({"business_intent": business_intent, "tables": out}, indent=1)

    @tool
    @guard
    def generate_bronze_sttm_tool(task_description: str) -> str:
        """Generate the Bronze STTM (raw copy + lineage metadata columns) from the profile. Only valid in the Bronze phase."""
        profile = json.loads(Path(profile_path).read_text(encoding="utf-8"))
        df = build_bronze_sttm(profile)
        p = _save(df, "bronze")
        return f"Bronze STTM written: {p} ({len(df)} rules)"

    @tool
    @guard
    def generate_silver_sttm_tool(task_description: str) -> str:
        """Generate the Silver STTM: null handling, deduplication, type casting, date standardisation, category normalisation, anomaly flags."""
        df = build_silver_sttm(bronze_paths)
        p = _save(df, "silver")
        return f"Silver STTM written: {p} ({len(df)} rules)"

    @tool
    @guard
    def generate_gold_sttm_tool(task_description: str) -> str:
        """Generate the Gold STTM: join rules across Silver tables plus the aggregate tables that answer the business question."""
        df = build_gold_sttm(silver_paths)
        p = _save(df, "gold")
        return f"Gold STTM written: {p} ({len(df)} rules, tables: {sorted(df[df.target_table != '*'].target_table.unique())})"

    gen = {"bronze": generate_bronze_sttm_tool, "silver": generate_silver_sttm_tool, "gold": generate_gold_sttm_tool}[layer]
    return [inspect_context_tool, gen]


def run_sttm_agent(llm, layer, run_id, business_intent, profile_path, bronze_paths, silver_paths, scratchpad, task_description):
    tools = make_sttm_tools(run_id, business_intent, profile_path, bronze_paths, silver_paths, scratchpad, layer)
    args = {"task_description": task_description}
    return run_agent("sttm_" + layer, llm, tools,
                     f"STTM Agent (designs the {layer.upper()} layer source-to-target mapping)", task_description, run_id,
                     {"layer": layer, "business_intent": business_intent, "task": task_description},
                     scratchpad, [f"sttm_{layer}_path"], [(tools[0], args), (tools[1], args)],
                     extra_prompt=f"\nYou only generate the {layer.upper()} STTM.")

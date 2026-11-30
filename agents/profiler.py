"""Agent 1 - Data Profiler: understands raw data and writes a machine-readable profile."""
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
from langchain_core.tools import tool

from agents.base import guard, run_agent
from core.config import DIRS
from core.transforms import date_format_of, infer_column_type

MEANINGS = {
    "transaction_id": "Unique id of a sales transaction (RET prefix = customer return)",
    "transaction_date": "Date the sale / return happened",
    "store_id": "Foreign key to the stores table",
    "product_id": "Foreign key to the products table",
    "product_name": "Name of the product sold",
    "category": "Product category",
    "quantity": "Units sold (negative = units returned)",
    "unit_price": "Price actually charged per unit",
    "total_amount": "Line value, expected quantity x unit_price",
    "customer_segment": "Customer tier (Premium / Standard / Budget / Loyal)",
    "payment_method": "How the customer paid",
    "standard_price": "List price of the product",
    "store_name": "Name of the store", "region": "Sales region", "city": "Store city", "state": "Store state",
}


def _meaning(col: str, ctype: str) -> str:
    if col in MEANINGS:
        return MEANINGS[col]
    return {"id": "Identifier", "date": "Date value", "integer": "Whole-number measure",
            "float": "Decimal measure", "categorical": "Low-cardinality label", "text": "Free text"}[ctype]


def table_name(path) -> str:
    return Path(path).stem


def read_raw(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str)


def profile_table(df: pd.DataFrame, name: str) -> dict:
    cols, notes = {}, []
    for c in df.columns:
        s = df[c]
        ctype = infer_column_type(s, c)
        info = {"inferred_type": ctype, "null_count": int(s.isna().sum()),
                "null_pct": round(100 * s.isna().mean(), 1), "unique_count": int(s.nunique()),
                "sample_values": s.dropna().astype(str).unique()[:3].tolist(),
                "semantic_meaning": _meaning(c, ctype)}
        if ctype in ("integer", "float"):
            n = pd.to_numeric(s, errors="coerce")
            info.update(min=float(n.min()), max=float(n.max()), mean=round(float(n.mean()), 2))
        if ctype == "date":
            fm = Counter(date_format_of(v) for v in s.dropna())
            info["date_formats"] = dict(fm)
            if len(fm) > 1:
                notes.append(f"{name}.{c}: {len(fm)} mixed date formats {list(fm)}")
        if ctype == "categorical":
            raw = s.dropna().astype(str).str.strip()
            info["top_values"] = raw.value_counts().head(15).to_dict()
            if raw.nunique() > raw.str.lower().str.rstrip(".").nunique():
                notes.append(f"{name}.{c}: casing variants of the same label")
        if info["null_pct"] >= 1:
            notes.append(f"{name}.{c}: {info['null_count']} nulls ({info['null_pct']}%)")
        cols[c] = info

    key = next((c for c in df.columns if c.endswith("_id")), None)
    t = {"row_count": len(df), "primary_key_candidate": key, "exact_duplicate_rows": int(df.duplicated().sum()),
         "columns": cols}
    if key:
        k = df[key].dropna()
        t["missing_key_rows"] = int(df[key].isna().sum())
        t["duplicate_key_rows"] = int(k.duplicated().sum())
        if t["duplicate_key_rows"]:
            notes.append(f"{name}: {t['duplicate_key_rows']} duplicate {key} values")
    if {"quantity", "unit_price", "total_amount"} <= set(df.columns):
        q, p, a = (pd.to_numeric(df[x], errors="coerce") for x in ("quantity", "unit_price", "total_amount"))
        bad = int(((q * p - a).abs() > 0.05).sum())
        t["total_mismatch_rows"] = bad
        if bad:
            notes.append(f"{name}: {bad} rows where total_amount != quantity x unit_price")
        if (q < 0).any():
            notes.append(f"{name}: {int((q < 0).sum())} return rows (negative quantity)")
        if "product_id" in df.columns:
            med = p.groupby(df["product_id"]).transform("median")
            out = int(((p / med) < 0.5).sum() + ((p / med) > 2).sum())
            t["price_outlier_rows"] = out
            if out:
                notes.append(f"{name}: {out} rows with unit_price far from the product's median price")
    return t, notes


def make_profiler_tools(files, run_id, business_intent, scratchpad):
    """Tool factory: file paths / run id are captured in the closure, never typed by the LLM."""

    @tool
    @guard
    def inspect_files_tool(task_description: str) -> str:
        """Lightweight CSV preview: shape, column names, dtypes and 3 sample values per column. Call this FIRST to plan."""
        out = {}
        for f in files:
            df = read_raw(f)
            out[table_name(f)] = {"shape": list(df.shape),
                                  "columns": {c: {"dtype": infer_column_type(df[c], c),
                                                  "samples": df[c].dropna().astype(str).unique()[:3].tolist()}
                                              for c in df.columns}}
        return json.dumps(out, indent=1)

    @tool
    @guard
    def profiler_tool(task_description: str) -> str:
        """Full column statistics (nulls, uniques, min/max/mean), join keys and data-quality notes; writes the profile JSON."""
        tables, notes, frames = {}, [], {}
        for f in files:
            name = table_name(f)
            frames[name] = read_raw(f)
            tables[name], n = profile_table(frames[name], name)
            notes += n
        id_cols = {n: {c for c in df.columns if c.endswith("_id")} for n, df in frames.items()}
        join_keys = sorted({c for n1 in id_cols for n2 in id_cols if n1 < n2 for c in id_cols[n1] & id_cols[n2]})
        profile = {"run_id": run_id, "generated_at": datetime.now().isoformat(timespec="seconds"),
                   "business_intent": business_intent, "tables": tables, "join_keys": join_keys,
                   "quality_notes": notes}
        path = DIRS["profiles"] / f"profile_combined_{datetime.now():%Y%m%d}_{run_id[:8]}.json"
        path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
        scratchpad["profile_path"] = str(path)
        summary = {"profile_path": str(path), "tables": {n: t["row_count"] for n, t in tables.items()},
                   "join_keys": join_keys, "quality_notes": notes}
        return json.dumps(summary, indent=1)

    return [inspect_files_tool, profiler_tool]


def run_profiler_agent(llm, run_id, files, business_intent, scratchpad, task_description):
    tools = make_profiler_tools(files, run_id, business_intent, scratchpad)
    args = {"task_description": task_description}
    return run_agent("profiler", llm, tools, "Data Profiler Agent (understands raw data structure and quality)",
                     task_description, run_id,
                     {"files": [str(f) for f in files], "business_intent": business_intent, "task": task_description},
                     scratchpad, ["profile_path"], [(tools[0], args), (tools[1], args)])

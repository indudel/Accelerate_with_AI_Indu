"""Agent 6 - Reporter Agent: answers the business question from Gold tables and writes an HTML report."""
import html
import json
import re
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
from langchain_core.tools import tool

from agents.base import guard, run_agent
from core.config import DIRS
from core.memory import store_document

CANNED_QUERIES = {
    "kpis": "SELECT SUM(gross_sales) AS gross_sales, SUM(returns_amount) AS returns_amount, "
            "SUM(net_revenue) AS net_revenue, SUM(units_sold) AS net_units, SUM(transactions) AS transactions "
            "FROM sales_by_category",
    "category": "SELECT category, net_revenue, gross_sales, returns_amount FROM sales_by_category ORDER BY net_revenue DESC",
    "region": "SELECT region, net_revenue FROM sales_by_region ORDER BY net_revenue DESC",
    "stores": "SELECT store_name, region, net_revenue FROM sales_by_store ORDER BY net_revenue DESC",
    "trend": "SELECT sale_month, net_revenue FROM monthly_sales_trend ORDER BY sale_month",
    "products": "SELECT product_name, category, net_revenue, units_sold FROM product_performance ORDER BY net_revenue DESC",
}


def make_reporter_tools(gold_paths, business_intent, run_id, scratchpad):
    state = {"con": None}

    def _con():
        if state["con"] is None:
            con = duckdb.connect()
            for p in gold_paths:
                con.register(Path(p).stem, pd.read_parquet(p))
            state["con"] = con
        return state["con"]

    @tool
    @guard
    def inspect_gold_tables_tool(task_description: str) -> str:
        """Quick preview of every Gold table: schema, row count and 3 sample rows. Plan your SQL approach from this."""
        out = {}
        for p in gold_paths:
            df = pd.read_parquet(p)
            out[Path(p).stem] = {"rows": len(df), "columns": list(df.columns), "sample": df.head(3).to_dict("records")}
        return json.dumps({"business_question": business_intent, "tables": out}, indent=1, default=str)

    @tool
    @guard
    def load_gold_data_tool(task_description: str) -> str:
        """Register the Gold Parquet files as DuckDB in-memory tables and return the catalog (exact column names, types, row counts)."""
        con = _con()
        cat = {}
        for p in gold_paths:
            t = Path(p).stem
            cols = con.execute(f"DESCRIBE {t}").fetchall()
            cat[t] = {"rows": con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0],
                      "columns": {c[0]: c[1] for c in cols}}
        scratchpad["loaded"] = True
        return json.dumps(cat, indent=1)

    @tool
    @guard
    def execute_query_tool(sql: str) -> str:
        """Run one ANSI SQL SELECT against the loaded Gold tables (DuckDB) and return rows as JSON. Retry once with a fixed query on error."""
        if not re.match(r"\s*(with|select)\b", sql, re.I):
            return "ERROR: only SELECT queries are allowed"
        df = _con().execute(sql).df()
        scratchpad.setdefault("queries", []).append({"sql": sql, "rows": df.head(50).to_dict("records")})
        return df.head(50).to_json(orient="records")

    return [inspect_gold_tables_tool, load_gold_data_tool, execute_query_tool], _con


# ---------------------------------------------------------------- report building
def _usd(x):
    return f"${x:,.0f}"


def fallback_summary(r: dict, quality: dict) -> str:
    k = r["kpis"].iloc[0]
    cat, reg, st, tr, pr = r["category"], r["region"], r["stores"], r["trend"], r["products"]
    share = lambda df, col: 100 * df[col].iloc[0] / df[col].sum()
    ret_rate = 100 * -k.returns_amount / k.gross_sales if k.gross_sales else 0
    worst = r["category"].assign(rate=lambda d: -d.returns_amount / d.gross_sales.replace(0, pd.NA)).sort_values("rate", ascending=False).iloc[0]
    growth = (tr.net_revenue.iloc[-1] / tr.net_revenue.iloc[0] - 1) * 100 if len(tr) > 1 else 0
    lines = [
        f"## Headline\nNet revenue is **{_usd(k.net_revenue)}** from {int(k.transactions):,} clean transactions "
        f"(gross sales {_usd(k.gross_sales)}, returns {_usd(-k.returns_amount)}, a {ret_rate:.1f}% return rate).",
        "## Key findings",
        f"- **{cat.category.iloc[0]}** is the top category at {_usd(cat.net_revenue.iloc[0])} ({share(cat, 'net_revenue'):.0f}% of net revenue).",
        f"- **{reg.region.iloc[0]}** is the strongest region ({_usd(reg.net_revenue.iloc[0])}, {share(reg, 'net_revenue'):.0f}%); "
        f"weakest is **{reg.region.iloc[-1]}** ({_usd(reg.net_revenue.iloc[-1])}).",
        f"- Best store: **{st.store_name.iloc[0]}** ({_usd(st.net_revenue.iloc[0])}); lowest: **{st.store_name.iloc[-1]}** ({_usd(st.net_revenue.iloc[-1])}).",
        f"- Top product: **{pr.product_name.iloc[0]}** ({_usd(pr.net_revenue.iloc[0])}). Top 3 products make up "
        f"{100 * pr.net_revenue.head(3).sum() / pr.net_revenue.sum():.0f}% of net revenue.",
        f"- Returns hit hardest in **{worst.category}** ({worst.rate * 100:.1f}% of its gross sales).",
        f"- Monthly net revenue moved from {_usd(tr.net_revenue.iloc[0])} ({tr.sale_month.iloc[0]}) to "
        f"{_usd(tr.net_revenue.iloc[-1])} ({tr.sale_month.iloc[-1]}), {growth:+.0f}%.",
        "## Recommendations\n- Protect availability of the top 3 products and top category - they carry most of the revenue.\n"
        f"- Investigate return drivers in {worst.category}; consider quality checks or clearer product information.\n"
        f"- Review assortment / promotion in {reg.region.iloc[-1]} and at {st.store_name.iloc[-1]}.",
    ]
    return "\n\n".join(lines)


def llm_to_markdown(text: str) -> str:
    """Models sometimes answer with an HTML page or code fences. Reduce to plain markdown; never embed their HTML."""
    t = re.sub(r"```(?:html|markdown|md)?", "", text)
    t = re.sub(r"(?is)<(script|style|head)\b.*?</\1>", "", t)
    t = re.sub(r"(?i)<h[1-6][^>]*>(.*?)</h[1-6]>", r"\n## \1\n", t)
    t = re.sub(r"(?i)<li[^>]*>", "\n- ", t)
    t = re.sub(r"(?i)</?(p|br|ul|ol|div|body|html)[^>]*>", "\n", t)
    t = re.sub(r"(?i)</?(strong|b)>", "**", t)
    t = re.sub(r"<[^>]+>", "", t)
    t = html.unescape(t).replace("**HTML Report**", "")
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def md_to_html(md: str) -> str:
    out, in_list = [], False
    for line in md.splitlines():
        s = html.escape(line.rstrip())
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        if s.startswith("- ") or s.startswith("* "):
            if not in_list:
                out.append("<ul>"); in_list = True
            out.append(f"<li>{s[2:]}</li>")
            continue
        if in_list:
            out.append("</ul>"); in_list = False
        if s.startswith("#"):
            out.append(f"<h3>{s.lstrip('# ').strip()}</h3>")
        elif s.strip():
            out.append(f"<p>{s}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def build_report(run_id, business_intent, r, summary_md, quality) -> str:
    k = r["kpis"].iloc[0]
    figs = [
        px.bar(r["category"], x="category", y="net_revenue", title="Net revenue by category", text_auto=".3s"),
        px.pie(r["region"], names="region", values="net_revenue", title="Net revenue share by region"),
        px.line(r["trend"], x="sale_month", y="net_revenue", markers=True, title="Monthly net revenue"),
        px.bar(r["products"].head(10), x="net_revenue", y="product_name", orientation="h", title="Top 10 products by net revenue"),
        px.scatter(r["products"], x="units_sold", y="net_revenue", color="category", hover_name="product_name",
                   title="Units sold vs net revenue (per product)"),
    ]
    for f in figs:
        f.update_layout(template="plotly_white", margin=dict(l=40, r=20, t=50, b=40), height=380)
    figs[3].update_yaxes(autorange="reversed")
    chart_html = "".join(f'<div class="card">{f.to_html(full_html=False, include_plotlyjs=True if i == 0 else False)}</div>'
                         for i, f in enumerate(figs))
    kpi = lambda label, val: f'<div class="kpi"><span>{label}</span><b>{val}</b></div>'
    q_rows = ""
    for t, s in quality.items():
        q_rows += f"<tr><td>{t}</td><td>{html.escape(', '.join(f'{a.replace('_', ' ')}: {b}' for a, b in s.items()))}</td></tr>"
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Retail Executive Report</title><style>
body{{font-family:Segoe UI,Arial,sans-serif;background:#f4f6f4;color:#222;margin:0;padding:24px}}
h1{{margin:0 0 4px}} .sub{{color:#555;margin-bottom:18px}} .grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
.card{{background:#fff;border-radius:8px;padding:12px;box-shadow:0 1px 3px #0002}} .kpis{{display:flex;gap:12px;margin:16px 0;flex-wrap:wrap}}
.kpi{{background:#fff;border-left:5px solid #86bc25;border-radius:6px;padding:10px 16px;box-shadow:0 1px 3px #0002}}
.kpi span{{display:block;font-size:12px;color:#666}} .kpi b{{font-size:22px}} table{{border-collapse:collapse;width:100%;font-size:13px}}
td{{border-bottom:1px solid #ddd;padding:6px;vertical-align:top}}</style></head><body>
<h1>Retail Executive Report</h1><div class="sub">Business question: {html.escape(business_intent)}<br>Run {run_id[:8]} · {datetime.now():%Y-%m-%d %H:%M}</div>
<div class="kpis">{kpi('Net revenue', _usd(k.net_revenue))}{kpi('Gross sales', _usd(k.gross_sales))}{kpi('Returns', _usd(-k.returns_amount))}
{kpi('Net units', f'{int(k.net_units):,}')}{kpi('Transactions', f'{int(k.transactions):,}')}</div>
<div class="card">{md_to_html(summary_md)}</div><br><div class="grid">{chart_html}</div><br>
<div class="card"><h3>Data-quality actions (Silver layer)</h3><table>{q_rows}</table></div></body></html>"""


def run_reporter_agent(llm, run_id, gold_paths, business_intent, quality, scratchpad, task_description):
    tools, get_con = make_reporter_tools(gold_paths, business_intent, run_id, scratchpad)
    args = {"task_description": task_description}
    extra = ("\nGold tables: sales_by_category, sales_by_region, sales_by_store, monthly_sales_trend, product_performance. "
             "Columns include net_revenue, gross_sales, returns_amount (negative), units_sold, transactions. "
             "Answer the business question with 3-5 execute_query_tool queries, then write the executive summary in markdown: "
             "a '## Headline', '## Key findings' bullets with exact numbers from the query results, and '## Recommendations'. "
             "Use only numbers returned by your queries. "
             "Output plain markdown ONLY - no HTML, no code fences, no title line. Net revenue = gross sales + returns (returns are negative).")
    summary = run_agent("reporter", llm, tools, "Reporter Agent (turns Gold data into an executive answer)",
                        f"{task_description}\nBusiness question: {business_intent}", run_id,
                        {"gold": gold_paths, "business_intent": business_intent}, scratchpad, ["loaded"],
                        [(tools[0], args), (tools[1], args)], extra_prompt=extra)
    con = get_con()
    results = {k: con.execute(q).df() for k, q in CANNED_QUERIES.items()}  # deterministic data for charts + KPIs
    cleaned = llm_to_markdown(summary)
    used_llm = bool(scratchpad.get("queries")) and "## " in cleaned and len(cleaned) > 200
    summary_md = cleaned if used_llm else fallback_summary(results, quality)
    path = DIRS["reports"] / f"report_{run_id[:8]}.html"
    path.write_text(build_report(run_id, business_intent, results, summary_md, quality), encoding="utf-8")
    store_document(f"report_{run_id[:8]}", summary_md, {"run_id": run_id, "business_intent": business_intent})
    scratchpad["report_path"] = str(path)
    return summary_md

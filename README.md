# Agentic Retail Medallion Pipeline

Built from the "Accelerate with AI - Engineering Lab Session" deck. Six agents plus a supervisor turn messy
retail CSVs (`sales_data`, `products`, `stores`) into Bronze -> Silver -> Gold tables and an HTML executive report.
Humans approve each Source-to-Target Mapping (STTM) before it executes.

## Run

```powershell
python -m venv C:\rmp_venv                      # short path avoids Windows long-path pip errors
C:\rmp_venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env                           # optional: add an LLM key
C:\rmp_venv\Scripts\python.exe -m streamlit run streamlit_app.py     # UI with approval gates
C:\rmp_venv\Scripts\python.exe run_pipeline.py --auto-approve        # CLI
```

With no API key it runs **offline**: the same tools run in a fixed order and no LLM is called. With a key
(`GROQ_API_KEY`, `GOOGLE_API_KEY` or `ANTHROPIC_API_KEY`), each agent is a LangChain ReAct agent
(`create_agent(llm, tools, system_prompt)`) that inspects, plans, then calls its tools. If the LLM skips or
fails a step, the deterministic fallback completes it and the trace records it.

## Layout (matches the deck's repository map)

| Path | Role |
|---|---|
| `streamlit_app.py` | UI: upload, STTM review/edit/approve, report viewer |
| `agents/orchestrator.py` | Supervisor: run_id, `PipelineState`, 4 phases, HITL gates, audit + trace |
| `agents/profiler.py` | Agent 1: profile JSON (stats, semantic meanings, join keys, quality notes) |
| `agents/sttm_generator.py` | Agent 2: Bronze / Silver / Gold STTM CSVs |
| `agents/bronze_agent.py` | Agent 3: CSV -> Parquet + lineage columns |
| `agents/silver_agent.py` | Agent 4: cleansing per STTM |
| `agents/gold_agent.py` | Agent 5: outer-join + `groupby().agg()` Gold tables |
| `agents/reporter.py` | Agent 6: DuckDB SQL, Plotly charts, HTML report |
| `core/` | `config`, `audit`, `observability` (AgentTrace), `memory`, shared `transforms` |
| `data/` | `bronze silver gold sttm profiles reports traces audit` (per-run subfolders for layers) |

Design patterns from the deck: tool factory + closures (tools know their paths), `scratchpad` dict within a phase
and `PipelineState` between phases, ReAct loop, human-in-the-loop gates, AgentTrace observability.

## What the Silver layer fixes in the sample data

Mixed date formats (ISO, `MM/DD/YYYY`, `MM-DD-YYYY`; dashed dates assumed month-first), category and segment
variants (`Elec.`, `Sporting Goods`, `Prem`, `Std`...), duplicate transactions, rows with no `transaction_id`
(dropped), missing `store_id` (filled `UNKNOWN`), `total_amount` != quantity x unit_price (recomputed), and
price anomalies (`unit_price` more than 2x / under 0.5x the product median) which are flagged and excluded from Gold.
Returns (`RET...`, negative quantity) are kept and reported as gross sales vs returns vs net revenue.

## Notes

- ChromaDB is optional: `core/memory.py` uses it if installed, otherwise a JSON file.
- The LLM path has not been run against a live provider in this build (no key was available); the offline path
  and the Streamlit flow were run end to end.

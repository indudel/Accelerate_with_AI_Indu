"""Supervisor / Orchestrator: owns run_id, PipelineState, phases, handoffs, HITL gates, audit and tracing.

The supervisor is itself a ReAct agent whose tools are the sub-agents. It runs one phase at a time and
the pipeline stops at each STTM approval gate until a human approves (status = 'awaiting_*_approval').
Handoff: `scratchpad` (a plain dict captured by tool closures) lives within a phase; at the end of the
phase it is copied into `PipelineState`, which is the only thing passed between phases / to Streamlit.
"""
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.tools import tool

from agents.base import guard, run_agent
from agents.bronze_agent import run_bronze_agent
from agents.gold_agent import run_gold_agent
from agents.profiler import run_profiler_agent
from agents.reporter import run_reporter_agent
from agents.silver_agent import run_silver_agent
from agents.sttm_generator import run_sttm_agent
from core.audit import AuditLogger
from core.config import DEFAULT_BUSINESS_INTENT, get_llm, llm_provider
from core.memory import store_document

APPROVAL_STATUS = {1: "awaiting_bronze_approval", 2: "awaiting_silver_approval", 3: "awaiting_gold_approval", 4: "complete"}
NEXT_PHASE = {"created": 1, "awaiting_bronze_approval": 2, "awaiting_silver_approval": 3, "awaiting_gold_approval": 4}

PHASE_GOALS = {
    1: "Profile the raw CSV files, then generate the Bronze STTM from the profile.",
    2: "Execute the approved Bronze ingestion, then generate the Silver STTM from the Bronze Parquet files.",
    3: "Execute the approved Silver cleansing, then generate the Gold STTM from the Silver Parquet files.",
    4: "Materialise the Gold tables from the approved Gold STTM, then have the Reporter answer the business question.",
}


@dataclass
class PipelineState:
    run_id: str
    uploaded_files: list
    business_intent: str
    status: str = "created"
    phase: int = 0
    profile_path: str | None = None
    sttm_bronze_path: str | None = None
    bronze_output_paths: list = field(default_factory=list)
    sttm_silver_path: str | None = None
    silver_output_paths: list = field(default_factory=list)
    silver_stats: dict = field(default_factory=dict)
    sttm_gold_path: str | None = None
    gold_output_paths: list = field(default_factory=list)
    report_path: str | None = None
    supervisor_notes: list = field(default_factory=list)
    error: str | None = None


def start_pipeline(files, business_intent: str = "") -> PipelineState:
    state = PipelineState(run_id=str(uuid.uuid4()), uploaded_files=[str(Path(f)) for f in files],
                          business_intent=business_intent.strip() or DEFAULT_BUSINESS_INTENT)
    AuditLogger(state.run_id).log("pipeline_created", files=state.uploaded_files, intent=state.business_intent,
                                  llm_provider=llm_provider())
    store_document(f"intent_{state.run_id[:8]}", state.business_intent, {"run_id": state.run_id})
    return state


def _phase_tools(phase, state, scratchpad, llm):
    """Build the sub-agent tools for one phase. Paths / run_id are closed over, not typed by the LLM."""
    s = state

    def sttm(layer):
        return agent_tool("run_sttm_agent", f"Run the STTM Agent to generate the {layer.upper()} source-to-target mapping CSV.",
                          # WITHIN a phase the previous tool's output arrives via the scratchpad
                          lambda td: run_sttm_agent(llm, layer, s.run_id, s.business_intent,
                                                    scratchpad.get("profile_path") or s.profile_path,
                                                    scratchpad.get("bronze_output_paths") or s.bronze_output_paths,
                                                    scratchpad.get("silver_output_paths") or s.silver_output_paths,
                                                    scratchpad, td))

    def agent_tool(name, desc, fn):
        @tool(name, description=desc)
        @guard
        def t(task_description: str) -> str:
            return fn(task_description)
        return t

    if phase == 1:
        return [agent_tool("run_profiler_agent", "Run the Data Profiler Agent on the raw CSV files.",
                           lambda td: run_profiler_agent(llm, s.run_id, s.uploaded_files, s.business_intent, scratchpad, td)),
                sttm("bronze")], ["profile_path", "sttm_bronze_path"]
    if phase == 2:
        return [agent_tool("run_bronze_agent", "Run the Bronze Agent: ingest raw CSVs to Parquet using the approved Bronze STTM.",
                           lambda td: run_bronze_agent(llm, s.run_id, s.uploaded_files, s.sttm_bronze_path, scratchpad, td)),
                sttm("silver")], ["bronze_output_paths", "sttm_silver_path"]
    if phase == 3:
        return [agent_tool("run_silver_agent", "Run the Silver Agent: cleanse Bronze Parquet using the approved Silver STTM.",
                           lambda td: run_silver_agent(llm, s.run_id, s.bronze_output_paths, s.sttm_silver_path, scratchpad, td)),
                sttm("gold")], ["silver_output_paths", "sttm_gold_path"]
    return [agent_tool("run_gold_agent", "Run the Gold Agent: materialise Gold tables using the approved Gold STTM.",
                       lambda td: run_gold_agent(llm, s.run_id, s.silver_output_paths, s.sttm_gold_path, s.business_intent, scratchpad, td)),
            agent_tool("run_reporter_agent", "Run the Reporter Agent: answer the business question and write the HTML report.",
                       lambda td: run_reporter_agent(llm, s.run_id, s.gold_output_paths or scratchpad.get("gold_output_paths", []),
                                                     s.business_intent, s.silver_stats, scratchpad, td))], \
        ["gold_output_paths", "report_path"]


def run_phase(state: PipelineState, phase: int, llm="auto") -> PipelineState:
    """Run one phase, copy the scratchpad into PipelineState, then stop at the next HITL gate."""
    llm = get_llm() if llm == "auto" else llm
    audit, scratchpad = AuditLogger(state.run_id), {}
    state.phase, state.status, state.error = phase, f"running_phase_{phase}", None
    audit.log("phase_start", phase=phase, goal=PHASE_GOALS[phase], mode="llm" if llm else "offline")
    try:
        tools, required = _phase_tools(phase, state, scratchpad, llm)

        fallback = [(t, {"task_description": PHASE_GOALS[phase]}) for t in tools]

        note = run_agent("supervisor", llm, tools, "Supervisor Agent (thinks, plans and dispatches the other agents)",
                         PHASE_GOALS[phase], state.run_id,
                         {"phase": phase, "goal": PHASE_GOALS[phase], "business_intent": state.business_intent},
                         scratchpad, required, fallback,
                         extra_prompt="\nCall each sub-agent tool exactly once, in order, with a clear goal description. "
                                      "If a tool returns ERROR, adapt the goal and retry once.")
        for key, value in scratchpad.items():  # scratchpad -> PipelineState
            if hasattr(state, key):
                setattr(state, key, value)
        state.supervisor_notes.append({"phase": phase, "note": note[:600]})
        state.status = APPROVAL_STATUS[phase]
        audit.log("phase_complete", phase=phase, status=state.status,
                  outputs={k: scratchpad[k] for k in required if k in scratchpad})
    except Exception as exc:
        state.status, state.error = "failed", f"{type(exc).__name__}: {exc}"
        audit.log("phase_fail", phase=phase, error=state.error, trace=traceback.format_exc()[-1500:])
    return state


def run_next(state: PipelineState, llm="auto") -> PipelineState:
    """Advance to the next phase after the previous gate was approved (or from 'created')."""
    if state.status not in NEXT_PHASE:
        raise ValueError(f"Cannot advance from status '{state.status}'")
    AuditLogger(state.run_id).log("human_approval", approved_status=state.status)
    return run_phase(state, NEXT_PHASE[state.status], llm)

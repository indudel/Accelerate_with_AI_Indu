"""Shared ReAct-agent runner used by every agent.

Online mode  : create_agent(llm, tools, system_prompt) runs the THINK -> INSPECT -> PLAN -> ACT -> VERIFY loop.
Offline mode : no LLM key configured, so the same tools are called in the same order deterministically.
Either way the agent's work is verified against the scratchpad; if the LLM skipped the job the
deterministic fallback completes it, so the pipeline never silently produces nothing.
"""
import functools

from langchain_core.messages import HumanMessage

from core.observability import AgentTrace, message_text

try:
    from langchain.agents import create_agent
except ImportError:  # older langgraph-only installs
    from langgraph.prebuilt import create_react_agent

    def create_agent(model, tools, system_prompt=None):
        return create_react_agent(model, tools, prompt=system_prompt)


REACT_PREAMBLE = (
    "You are the {role} in an agentic retail Medallion data pipeline.\n"
    "Follow THINK -> INSPECT -> PLAN -> ACT -> VERIFY:\n"
    "1. THINK about the goal.  2. Call the inspect tool FIRST.  3. State your plan in one or two sentences.\n"
    "4. Call the execution tool(s).  5. VERIFY the tool result; if it starts with 'ERROR', adapt and retry once.\n"
    "Tools already know every file path and run id - never invent paths; pass only a short goal description.\n"
    "Finish with a one-paragraph summary of what you produced.\n"
)


def guard(fn):
    """Turn exceptions inside a tool into an 'ERROR: ...' string so the agent can adapt."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            return f"ERROR: {type(exc).__name__}: {exc}"
    return wrapper


def run_agent(name, llm, tools, role_prompt, task, run_id, inputs, scratchpad,
              required_keys, fallback_calls, extra_prompt=""):
    """Run one agent invocation. fallback_calls = [(tool, args), ...] executed if work is missing."""
    trace = AgentTrace(name, run_id, inputs)
    final = ""
    try:
        if llm is not None:
            try:
                agent = create_agent(llm, tools, system_prompt=REACT_PREAMBLE.format(role=role_prompt) + extra_prompt)
                result = agent.invoke({"messages": [HumanMessage(content=task)]},
                                      config={"recursion_limit": 30})
                trace.extract_from_messages(result["messages"])
                final = message_text(result["messages"][-1].content)
            except Exception as exc:  # bad key, rate limit, tool-calling unsupported...
                trace.note(f"LLM run failed ({type(exc).__name__}: {str(exc)[:200]}); using deterministic fallback")
                final = ""
        missing = [k for k in required_keys if k not in scratchpad]
        if missing:
            last = ""
            for tool, args in fallback_calls:
                last = tool.invoke(args)
                trace.record_tool_call(tool.name, args, last)
            still = [k for k in required_keys if k not in scratchpad]
            if still:
                raise RuntimeError(f"{name} did not produce {still}. Last tool output: {last}")
            final = final or f"{name}: completed by deterministic fallback. {str(last)[:300]}"
        trace.finish("success", output={k: scratchpad.get(k) for k in required_keys})
        return final or f"{name}: done"
    except Exception as exc:
        trace.finish("failed", error=f"{type(exc).__name__}: {exc}")
        raise

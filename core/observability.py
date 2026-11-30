"""AgentTrace - traces agent reasoning and tool calls, one JSON file per agent+run."""
import json
import time
from datetime import datetime

from core.config import DIRS


def message_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # Anthropic-style content blocks
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


class AgentTrace:
    def __init__(self, agent: str, run_id: str, inputs: dict | None = None):
        self.agent, self.run_id = agent, run_id
        self.record = {"agent": agent, "run_id": run_id, "started": datetime.now().isoformat(timespec="seconds"),
                       "input": inputs or {}, "plan": None, "tool_calls": [], "reasoning_steps": [],
                       "output": None, "duration_seconds": None, "status": "running", "mode": "offline"}
        self._t0 = time.time()

    def extract_from_messages(self, messages):
        """Parse a LangGraph result['messages'] list: AIMessage / ToolMessage / HumanMessage."""
        self.record["mode"] = "llm"
        for m in messages:
            kind = type(m).__name__
            text = message_text(getattr(m, "content", ""))
            self.record["reasoning_steps"].append({"type": kind, "content": text[:2000]})
            if kind == "AIMessage":
                if self.record["plan"] is None and text.strip():
                    self.record["plan"] = text[:2000]
                for tc in getattr(m, "tool_calls", None) or []:
                    self.record["tool_calls"].append({"name": tc.get("name"), "args": tc.get("args")})

    def record_tool_call(self, name: str, args: dict, result: str):
        self.record["tool_calls"].append({"name": name, "args": args})
        self.record["reasoning_steps"].append({"type": "ToolMessage", "content": str(result)[:2000]})

    def note(self, text: str):
        self.record["reasoning_steps"].append({"type": "Note", "content": text})

    def finish(self, status: str = "success", output=None, error: str | None = None):
        self.record.update(status=status, output=output, error=error,
                           duration_seconds=round(time.time() - self._t0, 2))
        path = DIRS["traces"] / f"trace_{self.agent}_{self.run_id[:8]}.json"
        existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        existing.append(self.record)  # appended per invocation
        path.write_text(json.dumps(existing, indent=2, default=str), encoding="utf-8")
        return path

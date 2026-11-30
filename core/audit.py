"""AuditLogger - logs every phase / agent action to a JSON file."""
import json
from datetime import datetime

from core.config import DIRS


class AuditLogger:
    def __init__(self, run_id: str):
        self.run_id = run_id
        self.path = DIRS["audit"] / f"audit_{run_id[:8]}.json"

    def _read(self) -> list:
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return []

    def log(self, event: str, **details):
        entries = self._read()
        entries.append({"ts": datetime.now().isoformat(timespec="seconds"),
                        "run_id": self.run_id, "event": event, **details})
        self.path.write_text(json.dumps(entries, indent=2, default=str), encoding="utf-8")

    def events(self, event: str | None = None) -> list:
        return [e for e in self._read() if event is None or e["event"] == event]

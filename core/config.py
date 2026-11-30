"""Paths, API keys and LLM provider settings."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional
    load_dotenv = None

ROOT = Path(__file__).resolve().parent.parent
if load_dotenv:
    load_dotenv(ROOT / ".env")

DATA = ROOT / "data"
SAMPLE_DIR = ROOT / "sample_data"
DIRS = {k: DATA / k for k in
        ["bronze", "silver", "gold", "sttm", "profiles", "reports", "traces", "audit"]}
for _d in DIRS.values():
    _d.mkdir(parents=True, exist_ok=True)

DEFAULT_BUSINESS_INTENT = (
    "Which product categories, regions and stores drive the most revenue, "
    "and how are returns affecting net sales?"
)


def layer_dir(layer: str, run_id: str) -> Path:
    """data/<layer>/<run_id[:8]>/ - one folder per run so runs never overwrite each other."""
    p = DIRS[layer] / run_id[:8]
    p.mkdir(parents=True, exist_ok=True)
    return p


def llm_provider() -> str:
    """LLM_PROVIDER = groq | google | anthropic | none. Auto-detected from API keys if unset."""
    p = os.getenv("LLM_PROVIDER", "").strip().lower()
    if p:
        return p
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    if os.getenv("GOOGLE_API_KEY"):
        return "google"
    return "none"


def get_llm():
    """Return a LangChain chat model, or None for offline (deterministic) mode."""
    provider = llm_provider()
    model = os.getenv("LLM_MODEL", "").strip()
    try:
        if provider == "groq":
            from langchain_groq import ChatGroq
            return ChatGroq(model=model or "llama-3.3-70b-versatile", temperature=0)
        if provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI
            return ChatGoogleGenerativeAI(model=model or "gemini-2.0-flash", temperature=0)
        if provider == "anthropic":
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(model=model or "claude-sonnet-5-5")  # newer models reject non-default temperature
    except Exception as exc:  # missing package / missing key
        print(f"[config] LLM provider '{provider}' unavailable ({exc}); running offline.")
    return None

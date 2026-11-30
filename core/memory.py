"""Memory store - persists documents (business intent, reports) for agent context.

Uses ChromaDB when installed, otherwise a JSON file, behind the same two functions.
"""
import json
from datetime import datetime

from core.config import DATA

_STORE = DATA / "memory.json"

try:  # optional
    import chromadb
    _chroma = chromadb.PersistentClient(path=str(DATA / "chroma")).get_or_create_collection("pipeline_memory")
except Exception:
    _chroma = None


def store_document(doc_id: str, text: str, metadata: dict | None = None) -> None:
    metadata = {k: str(v) for k, v in (metadata or {}).items()}
    if _chroma is not None:
        _chroma.upsert(ids=[doc_id], documents=[text], metadatas=[metadata or {"_": ""}])
        return
    docs = json.loads(_STORE.read_text(encoding="utf-8")) if _STORE.exists() else {}
    docs[doc_id] = {"text": text, "metadata": metadata, "stored": datetime.now().isoformat(timespec="seconds")}
    _STORE.write_text(json.dumps(docs, indent=2), encoding="utf-8")


def search_documents(query: str, n: int = 3) -> list[dict]:
    if _chroma is not None:
        r = _chroma.query(query_texts=[query], n_results=n)
        return [{"id": i, "text": t} for i, t in zip(r["ids"][0], r["documents"][0])]
    docs = json.loads(_STORE.read_text(encoding="utf-8")) if _STORE.exists() else {}
    words = query.lower().split()
    scored = sorted(docs.items(), key=lambda kv: -sum(w in kv[1]["text"].lower() for w in words))
    return [{"id": k, "text": v["text"]} for k, v in scored[:n]]

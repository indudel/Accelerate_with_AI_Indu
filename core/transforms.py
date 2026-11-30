"""Shared data-cleansing helpers used by the profiler, STTM generator and Silver agent."""
import difflib
import re

import pandas as pd

DATE_PATTERNS = [
    ("%Y-%m-%d", r"^\d{4}-\d{1,2}-\d{1,2}$"),
    ("%m/%d/%Y", r"^\d{1,2}/\d{1,2}/\d{4}$"),
    ("%m-%d-%Y", r"^\d{1,2}-\d{1,2}-\d{4}$"),   # US month-first, consistent with the MM/DD/YYYY rows
]

SYNONYMS = {
    "clothing": "apparel", "cosmetics": "beauty", "sporting goods": "sports",
    "home": "home & kitchen", "kitchen": "home & kitchen",
}


def date_format_of(value) -> str | None:
    v = str(value).strip()
    for fmt, pat in DATE_PATTERNS:
        if re.match(pat, v):
            return fmt
    return None


def standardize_date(series: pd.Series) -> pd.Series:
    s = series.astype("object").where(series.notna(), None)
    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    for fmt, pat in DATE_PATTERNS:
        mask = s.map(lambda v: v is not None and re.match(pat, str(v).strip()) is not None)
        if mask.any():
            out.loc[mask] = pd.to_datetime(s[mask].astype(str).str.strip(), format=fmt)
    return out


def infer_column_type(series: pd.Series, name: str = "") -> str:
    """id | date | integer | float | categorical | text"""
    nn = series.dropna().astype(str).str.strip()
    nn = nn[nn != ""]
    if nn.empty:
        return "text"
    if name.lower().endswith("_id") or name.lower() == "id":
        return "id"
    if nn.map(lambda v: date_format_of(v) is not None).mean() >= 0.9:
        return "date"
    num = pd.to_numeric(nn, errors="coerce")
    if num.notna().mean() >= 0.95:
        return "integer" if nn[num.notna()].str.match(r"^-?\d+$").all() else "float"
    u, ratio = nn.nunique(), nn.nunique() / len(nn)
    return "categorical" if (u <= 12 and ratio <= 0.5) or (u <= 30 and ratio < 0.25) else "text"


# ---- categorical variant clustering ------------------------------------------------
def _norm(v) -> str:
    return str(v).strip().lower().rstrip(".")


def _subsequence(short: str, long: str) -> bool:
    it = iter(long)
    return all(ch in it for ch in short)


def is_variant(v: str, canon: str) -> bool:
    """True if v looks like a casing / prefix / abbreviation variant of canon (both normalised)."""
    if v == canon or canon.startswith(v):
        return True
    return len(v) <= 4 and len(v) >= 2 and v[0] == canon[0] and _subsequence(v, canon)


def cluster_variants(values) -> list[str]:
    """Pick canonical labels: the longest spellings that the shorter ones are variants of."""
    distinct = sorted({_norm(v) for v in values if pd.notna(v) and str(v).strip()}, key=lambda x: (-len(x), x))
    canon: list[str] = []
    for v in distinct:
        if not any(is_variant(v, c) for c in canon):
            canon.append(v)
    return [c.title() for c in canon]


def canonicalize_value(v, canon: list[str]):
    if pd.isna(v):
        return v
    n = _norm(v)
    lower = {c.lower(): c for c in canon}
    if n in lower:
        return lower[n]
    syn = SYNONYMS.get(n)
    if syn in lower:
        return lower[syn]
    for lc, c in lower.items():
        if is_variant(n, lc):
            return c
    close = difflib.get_close_matches(n, list(lower), n=1, cutoff=0.75)
    return lower[close[0]] if close else str(v).strip()


def canonicalize_series(series: pd.Series, canon: list[str]) -> pd.Series:
    return series.astype("object").map(lambda v: canonicalize_value(v, canon))

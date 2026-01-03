# src/m4/llm/query_evidence.py
"""
Query-evidence extraction (model-agnostic).

This module:
- Builds a strict prompt that forces JSON-only output.
- Parses potentially messy LLM output into a structured result.
- Normalizes the result into a stable schema.

Design goals:
- Provider/model agnostic (Gemini proxy today, DeepSeek later).
- Stable interface for downstream tools (notes.py, MCP).
- Robust parsing (handles code fences, extra text, minor format drift).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

Decision = Literal["Yes", "No", "Unclear"]


# -------------------------
# Public result schema
# -------------------------


@dataclass(frozen=True)
class QueryEvidenceResult:
    decision: Decision
    evidence: List[str]
    # optional metadata; useful for debugging but safe to omit in final user output
    confidence: Optional[float] = None  # 0..1 if provided by model
    notes: Optional[str] = None         # short non-sensitive note (no PHI)
    method: str = "llm"                 # e.g., "llm" or "heuristic_fallback"


# -------------------------
# Prompt building
# -------------------------


_SYSTEM_INSTRUCTIONS = """\
You are a careful clinical text analyst.

You MUST follow these rules:
1) Output MUST be a single JSON object and NOTHING else (no prose, no markdown, no code fences).
2) Do NOT invent facts. Use ONLY the provided text.
3) Evidence must be copied verbatim from the text (exact substrings). Do not paraphrase evidence.
4) Keep evidence minimal: return only the smallest spans/lines that support your decision.
5) If the text does not contain enough information, answer "Unclear".
6) If evidence contains conflicting information, answer "Unclear" and include the conflicting spans.
7) Do not include any patient identifiers beyond what is already present in the evidence spans.
"""


def build_query_evidence_messages(
    *,
    query: str,
    text: str,
    max_text_chars: int = 12000,
    max_evidence_items: int = 6,
) -> List[Dict[str, str]]:
    """
    Build provider-agnostic chat messages (system + user).

    We cap text length defensively. If you need chunking/summarization,
    do it upstream (e.g., notes tool) and call this per-chunk.
    """
    query = (query or "").strip()
    text = text or ""

    if not query:
        raise ValueError("query must be non-empty")
    if not text.strip():
        raise ValueError("text must be non-empty")

    if len(text) > max_text_chars:
        text = text[:max_text_chars]

    user_prompt = f"""\
TASK:
Given the clinical text below, determine whether it supports the query.

Return a JSON object with this exact schema:
{{
  "decision": "Yes" | "No" | "Unclear",
  "evidence": [ "<verbatim span 1>", "<verbatim span 2>", ... ],
  "confidence": <number between 0 and 1 or null>,
  "notes": "<short explanation, no PHI, optional>"
}}

QUERY:
{query}

TEXT:
{text}

CONSTRAINTS:
- evidence must be a JSON array with at most {max_evidence_items} items.
- Each evidence item must be copied exactly from TEXT (verbatim).
- If no good evidence exists, return an empty evidence array and decision "Unclear".
"""

    return [
        {"role": "system", "content": _SYSTEM_INSTRUCTIONS},
        {"role": "user", "content": user_prompt},
    ]


# -------------------------
# Parsing and normalization
# -------------------------


_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def parse_query_evidence_response(raw: str) -> QueryEvidenceResult:
    """
    Parse an LLM raw response into a normalized QueryEvidenceResult.

    Robust to:
    - Code fences
    - Extra leading/trailing text
    - Minor type drift (e.g., evidence as string)
    """
    raw = raw or ""
    raw = raw.strip()

    if not raw:
        return QueryEvidenceResult(decision="Unclear", evidence=[], notes="Empty model response.")

    # 1) If wrapped in ```json ...```, unwrap first
    m = _CODE_FENCE_RE.search(raw)
    if m:
        candidate = m.group(1).strip()
    else:
        candidate = raw

    # 2) Try direct JSON parse
    obj = _try_json_load(candidate)

    # 3) If direct parse fails, try to extract the first JSON object substring
    if obj is None:
        m2 = _JSON_OBJ_RE.search(candidate)
        if m2:
            obj = _try_json_load(m2.group(0))

    # 4) If still fails, fallback to Unclear
    if obj is None or not isinstance(obj, dict):
        return QueryEvidenceResult(
            decision="Unclear",
            evidence=[],
            notes="Failed to parse JSON from model response.",
        )

    return _normalize_obj(obj)


def _try_json_load(s: str) -> Optional[Any]:
    try:
        return json.loads(s)
    except Exception:
        return None


def _normalize_obj(obj: Dict[str, Any]) -> QueryEvidenceResult:
    decision_raw = obj.get("decision", "Unclear")
    decision = _normalize_decision(decision_raw)

    evidence_raw = obj.get("evidence", [])
    evidence = _normalize_evidence(evidence_raw)

    confidence_raw = obj.get("confidence", None)
    confidence = _normalize_confidence(confidence_raw)

    notes_raw = obj.get("notes", None)
    notes = _normalize_notes(notes_raw)

    # Hard safety: if decision is Yes/No but evidence empty, downgrade to Unclear
    if decision in ("Yes", "No") and not evidence:
        decision = "Unclear"
        if notes:
            notes = f"{notes} (downgraded: empty evidence)"
        else:
            notes = "Downgraded to Unclear: empty evidence."

    return QueryEvidenceResult(
        decision=decision,
        evidence=evidence,
        confidence=confidence,
        notes=notes,
        method="llm",
    )


def _normalize_decision(x: Any) -> Decision:
    if isinstance(x, str):
        s = x.strip().lower()
        if s in ("yes", "y", "true", "supported", "support"):
            return "Yes"
        if s in ("no", "n", "false", "not supported", "unsupported"):
            return "No"
        if s in ("unclear", "unknown", "insufficient", "ambiguous", "maybe"):
            return "Unclear"
    return "Unclear"


def _normalize_evidence(x: Any) -> List[str]:
    # evidence must be a list of strings
    if x is None:
        return []
    if isinstance(x, str):
        # Some models return a single string instead of list
        x = [x]
    if not isinstance(x, list):
        return []

    out: List[str] = []
    for item in x:
        if not isinstance(item, str):
            continue
        s = item.strip()
        if not s:
            continue
        # Avoid huge evidence spans
        if len(s) > 5000:
            s = s[:5000] + "…"
        out.append(s)

    # Deduplicate while preserving order
    dedup: List[str] = []
    seen = set()
    for s in out:
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        dedup.append(s)

    return dedup


def _normalize_confidence(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    # clamp to [0, 1]
    if v < 0:
        v = 0.0
    if v > 1:
        v = 1.0
    return v


def _normalize_notes(x: Any) -> Optional[str]:
    if x is None:
        return None
    if not isinstance(x, str):
        return None
    s = x.strip()
    if not s:
        return None
    # keep short
    if len(s) > 800:
        s = s[:800] + "…"
    return s


def result_to_json_string(res: QueryEvidenceResult) -> str:
    """Serialize result to a JSON string (stable keys)."""
    payload = {
        "decision": res.decision,
        "evidence": res.evidence,
        "confidence": res.confidence,
        "notes": res.notes,
        "method": res.method,
    }
    return json.dumps(payload, ensure_ascii=False)
